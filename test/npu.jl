# Tests that run designs on an NPU: the shape-generic designs and the runtime
# sequences they are built on, each result against the host. `runtests.jl`
# includes this file when the machine has an NPU (see `npu_present`), and it also
# runs on its own:
#
#     julia --project=test test/npu.jl
#
# The first run compiles the designs, which the on-disk cache then keeps.

using IRON
using IRON: PLANS, MatMulPlan, ConvPlan, shift_round_saturate
import Microfloats
using BFloat16s: BFloat16
import NNlib
using NNlib: relu, softmax, conv, maxpool
using Random: Xoshiro
using Test

# Whether an NPU is there to run on: the accelerator device of the driver, unless
# `IRON_TEST_NPU=0` asks to leave it alone.
npu_present() = get(ENV, "IRON_TEST_NPU", "1") != "0" && isdir("/dev/accel") &&
    any(startswith("accel"), readdir("/dev/accel"))

# What one core running `kernel` on the tiles `a` and `b` leaves in its output
# tile, of type `C`.
function run_on_core(kernel, a::Array, b::Array, ::Type{C}; stack_size::Int = 1024) where {C <: Tile}
    A, B = Tile{eltype(a), Tuple{size(a)...}}, Tile{eltype(b), Tuple{size(b)...}}
    fa, fb, fc = ObjectFifo{A}("a"), ObjectFifo{B}("b"), ObjectFifo{C}("c")
    rt = Runtime()
    start!(rt, Worker(kernel, [consumer(fa), consumer(fb), producer(fc)]; stack_size))
    fill!(rt, producer(fa), 1)
    fill!(rt, producer(fb), 2)
    drain!(rt, consumer(fc), 3)
    compiled = redirect_stdio(; stdout = devnull, stderr = devnull) do
        IRON.compile(Program(npu2, rt, [A, B, C]))
    end
    c = NPUArray{eltype(C)}(undef, C)
    IRON.run!(compiled, NPUArray(a), NPUArray(b), c)
    IRON.close_design!(compiled)
    return Array(c)
end

function widened_difference!(a::Tile{Float32, Tuple{16}}, b::Tile{BFloat16, Tuple{16}}, o::Tile{Float32, Tuple{16}})
    wide = Vec{16, Float32}(vload(Vec{16, BFloat16}, b, 1))
    vstore!(vload(Vec{16, Float32}, a, 1) - wide, o, 1)
    return nothing
end

function narrows_one!(a::Tile{Int32, Tuple{64}}, b::Tile{Int32, Tuple{64}}, o::Tile{Int8, Tuple{64}})
    vstore!(vsrs(Vec{64, Int8}, vload(Vec{64, Int32}, a, 1), Int32(2)), o, 1)
    return nothing
end

# A fused function that shifts its `Int32` lanes right.
halved(v) = v >> 1

# Fused functions of the kind that a user writes for numbers.
squared(x) = x^2
gelu_like(x) = 0.5f0 * x * (1 + tanh(0.7978846f0 * (x + 0.044715f0 * x^3)))

function shifted_right!(a::Tile{T, Tuple{N}}, b::Tile{T, Tuple{N}}, o::Tile{T, Tuple{N}}) where {T, N}
    vstore!(xor(vload(Vec{N, T}, a, 1) >> 3, vload(Vec{N, T}, b, 1) >> 1), o, 1)
    return nothing
end

# 2 where `a < b`, 1 where `a == b` and 0 elsewhere.
function orders!(a::Tile{BFloat16, Tuple{N}}, b::Tile{BFloat16, Tuple{N}}, o::Tile{BFloat16, Tuple{N}}) where {N}
    V = Vec{N, BFloat16}
    x, y = vload(V, a, 1), vload(V, b, 1)
    vstore!(vselect(vlt(x, y), V(2), vselect(veq(x, y), V(1), V(0))), o, 1)
    return nothing
end

# A value that the core compiler sees as computed: it compiles some operations on
# what a kernel loaded that it cannot compile on what the kernel computed.
@inline computed(x::Vec{N, T}) where {N, T <: AbstractFloat} = -(-x)
@inline computed(x::Vec) = x
@inline computed(x::AbstractFloat) = x * one(x)
@inline computed(x) = x

# A kernel that calls each function of `Fs` with `N` lanes at a time of its two
# tiles, and stores their results one after another.
struct OnLanes{Fs <: Tuple, N} end
@generated function (::OnLanes{Fs, N})(a::Tile{S}, b::Tile{T}, o::Tile) where {Fs, N, S, T}
    stores = [:(vstore!($(F.instance)(x, y), o, i + $(j - 1) * n)) for (j, F) in enumerate(Fs.parameters)]
    return quote
        n = length(typeof(a))
        for i in 1:$N:n
            x, y = computed(vload(Vec{$N, S}, a, i)), computed(vload(Vec{$N, T}, b, i))
            $(stores...)
        end
        return nothing
    end
end

# The same of one element at a time.
struct OnElements{Fs <: Tuple} end
@generated function (::OnElements{Fs})(a::Tile, b::Tile, o::Tile) where {Fs}
    stores = [:(o[i + $(j - 1) * n] = $(F.instance)(x, y)) for (j, F) in enumerate(Fs.parameters)]
    return quote
        n = length(typeof(a))
        for i in 1:n
            x, y = computed(a[i]), computed(b[i])
            $(stores...)
        end
        return nothing
    end
end

# What a core gives for each function of `fs`, which capture nothing, of the
# elements of `a` and `b`, as elements of type `O`: `N` lanes at a time, or one
# element at a time without `N`.
function on_core(fs::Tuple, N::Union{Int, Nothing}, a::Vector, b::Vector, ::Type{O} = eltype(a); stack_size::Int = 4096) where {O}
    kernel = N === nothing ? OnElements{Tuple{map(typeof, fs)...}}() : OnLanes{Tuple{map(typeof, fs)...}, N}()
    n = length(a)
    out = run_on_core(kernel, a, b, Tile{O, Tuple{length(fs) * n}}; stack_size)
    return [out[((j - 1) * n + 1):(j * n)] for j in eachindex(fs)]
end

# Whether the core's results `got` are what the host gives for each function of
# `fs`: the same numbers, and a NaN where the host has one. A zero may have the
# other sign, which the vector unit's negation does not keep. The first element
# that differs is shown.
function agrees(got, fs::Tuple, a::Vector, b::Vector)
    agreed = true
    for j in eachindex(fs)
        want = fs[j].(a, b)
        i = findfirst(k -> !(isequal(got[j][k], want[k]) || got[j][k] == want[k]), eachindex(want))
        i === nothing && continue
        @error "function $j of $(length(fs)) differs from the host" a = a[i] b = b[i] core = got[j][i] host = want[i]
        agreed = false
    end
    return agreed
end

if npu_present()
    @testset "functions of lanes on one core" begin
        rng = Xoshiro(5)
        special = Float32[0, -0.0, 1, -1, Inf, -Inf, NaN, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.0f38, -1.0f-30, 8388609]
        spread(n) = Float32[(rand(rng) + 0.5f0) * 2.0f0^rand(rng, -6:6) * rand(rng, (-1, 1)) for _ in 1:n]
        ordered = filter(!isnan, special)
        # With every special value, and without the NaN that orders differently.
        a, b = [special; spread(48)], [reverse(special); spread(48)]
        c, d = [ordered; spread(49)], [reverse(ordered); spread(49)]
        d[20:30] .= c[20:30]
        quarters = Float32[k / 4 for k in -32:31]
        small = Float32[rand(rng) * 16 - 8 for _ in 1:64]

        @testset "signs and comparisons of Float32 lanes" begin
            fs = ((x, y) -> -x, (x, y) -> abs(x), (x, y) -> copysign(x, y))
            got = on_core(fs, 16, a, b)
            @test agrees(got, fs, a, b)
            fs = (
                (x, y) -> max(x, y), (x, y) -> min(x, y),
                (x, y) -> sign(x), (x, y) -> clamp(x, -1, 1.5f0), (x, y) -> ifelse(x < y, x, y),
                (x, y) -> ifelse(x <= y, y, x), (x, y) -> ifelse(x == y, x, -y), (x, y) -> ifelse(x != y, 2.0f0, y),
            )
            got = on_core(fs, 16, c, d)
            @test agrees(got, fs, c, d)
        end

        @testset "rounding of Float32 lanes" begin
            fs = ((x, y) -> round(x), (x, y) -> floor(x), (x, y) -> ceil(x), (x, y) -> trunc(x))
            for x in ([special; spread(48)], quarters)
                got = on_core(fs, 16, x, x)
                @test agrees(got, fs, x, x)
            end
            fs = ((x, y) -> round(Int32, x), (x, y) -> floor(Int32, x), (x, y) -> ceil(Int32, x), (x, y) -> trunc(Int32, x))
            x = [quarters; 1000 .* small]
            got = on_core(fs, 16, x, x, Int32)
            @test agrees(got, fs, x, x)
            # With a narrowing in the same core, which sets how the core rounds
            # what it narrows: the float adder rounds as before.
            wide = rand(rng, Int32(-70000):Int32(70000), 64)
            narrowed = on_core(((x, y) -> round(x) + Vec{16, Float32}(Vec{16, Int32}(clamp(y >> 1, Int16))),), 16, quarters, wide)
            @test only(narrowed) == round.(quarters) .+ clamp.(wide .>> 1, Int16)
        end

        @testset "products and quotients of Float32 lanes" begin
            fs = (
                (x, y) -> x^2, (x, y) -> abs2(x) - x^3, (x, y) -> x^-2, (x, y) -> muladd(x, y, x),
                (x, y) -> evalpoly(x, (0.5f0, -1.0f0, 0.25f0)), (x, y) -> x / 3 + inv(y),
            )
            x, y = small, small[end:-1:1] .+ 9
            got = on_core(fs, 16, x, y)
            wanted = [Float32.(f.(Float64.(x), Float64.(y))) for f in fs]
            @test all(isapprox(got[j], wanted[j]; rtol = 5.0e-6) for j in eachindex(fs))
            @test isapprox(got[1], wanted[1]; rtol = 3.0e-7)
        end

        @testset "roots and exponentials of Float32 lanes" begin
            x = abs.(c)
            got = on_core(((x, y) -> sqrt(x), (x, y) -> IRON.inverse_sqrt(x + 1)), 16, x, x)
            @test isapprox(got[1], sqrt.(x); rtol = IRON.SQRT_ERROR)
            @test got[1][findall(v -> v == 0 || isinf(v), x)] == filter(v -> v == 0 || isinf(v), x)
            @test isapprox(got[2], Float32.(inv.(sqrt.(Float64.(x) .+ 1))); rtol = IRON.INVERSE_SQRT_ERROR)
            @test all(isnan, only(on_core(((x, y) -> sqrt(x),), 16, -small .- 9, small)))
            fs = ((x, y) -> exp2(x), (x, y) -> tanh(x), (x, y) -> IRON.logistic(x))
            x = [small; -60.0f0; 60.0f0; 4 .* small[1:14]]
            got = on_core(fs, 16, x, x)
            wide = Float64.(x)
            @test isapprox(got[1], Float32.(exp2.(wide)); rtol = 1.2e-5)
            @test maximum(abs, got[2] .- tanh.(wide)) < IRON.TANH_ERROR
            @test maximum(abs, got[3] .- IRON.logistic.(wide)) < IRON.LOGISTIC_ERROR
        end

        @testset "BFloat16 lanes" begin
            h(v) = BFloat16.(v)
            fs = (
                (x, y) -> -x, (x, y) -> abs(x), (x, y) -> copysign(x, y), (x, y) -> sign(x), (x, y) -> x^2,
                (x, y) -> clamp(x, -1, 2), (x, y) -> ifelse(x <= y, x, y), (x, y) -> ifelse(x == y, -x, y),
            )
            x, y = h([c; c]), h([d; d])
            got = on_core(fs, 32, x, y)
            @test agrees(got, fs, x, y)
            # Sixteen lanes go through `Float32`.
            fs = ((x, y) -> round(x), (x, y) -> floor(x), (x, y) -> abs(x), (x, y) -> copysign(x, y))
            x = h([quarters[1:48]; special])
            got = on_core(fs, 16, x, reverse(x))
            @test agrees(got, fs, x, reverse(x))
            fs = ((x, y) -> sqrt(x), (x, y) -> x / y, (x, y) -> tanh(x), (x, y) -> inv(y))
            x, y = h(abs.(small)), h(small .+ 9)
            got = on_core(fs, 16, x, y)
            wanted = [f.(Float64.(x), Float64.(y)) for f in fs]
            # Within one place of a `BFloat16`.
            @test all(isapprox(Float64.(got[j]), wanted[j]; rtol = 2.0^-7) for j in eachindex(fs))
            # Integer lanes of the same width, 32 at a time.
            x = h(quarters)
            got = on_core(((x, y) -> trunc(Int16, x), (x, y) -> Vec{32, Int16}(x + x)), 32, x, x, Int16)
            @test got[1] == trunc.(Int16, x) && got[2] == trunc.(Int16, x .+ x)
            n = rand(rng, Int16(-200):Int16(200), 64)
            @test only(on_core(((x, y) -> Vec{32, BFloat16}(x),), 32, n, n, BFloat16)) == BFloat16.(n)
        end

        @testset "integer lanes" begin
            for (T, N) in ((Int32, 16), (Int16, 32), (UInt32, 16))
                x, y = rand(rng, T, 64), rand(rng, T, 64)
                x[1:4] .= (typemin(T), typemax(T), zero(T), T(7))
                y[20:30] .= x[20:30]
                fs = (
                    (x, y) -> -x, (x, y) -> abs(x), (x, y) -> sign(x), (x, y) -> ~x & 0x0f0f, (x, y) -> x * y,
                    (x, y) -> x^2 - x^3, (x, y) -> clamp(x, 0x03, 0x64), (x, y) -> ifelse(x <= y, x, y),
                    (x, y) -> ifelse(x != y, x, -y), (x, y) -> muladd(x, y, x),
                )
                got = on_core(fs, N, x, y)
                @test agrees(got, fs, x, y)
            end
            x, y = rand(rng, Int8, 64), rand(rng, Int8, 64)
            x[1:4] .= (typemin(Int8), typemax(Int8), Int8(0), Int8(7))
            fs = ((x, y) -> -x, (x, y) -> abs(x), (x, y) -> sign(x), (x, y) -> x * y, (x, y) -> x^3, (x, y) -> clamp(x, y, y | 3))
            got = on_core(fs, 64, x, y)
            @test agrees(got, fs, x, y)

            # To other element types.
            x = rand(rng, Int32(-70000):Int32(70000), 64)
            x[1:4] .= (typemin(Int32), typemax(Int32), Int32(127), Int32(-129))
            @test only(on_core(((x, y) -> clamp(x, Int8),), 16, x, x, Int8)) == clamp.(x, Int8)
            fs = ((x, y) -> clamp(x, Int16),)
            @test agrees(on_core(fs, 16, x, x, Int16), fs, x, x)
            fs = ((x, y) -> x % Int16,)
            @test agrees(on_core(fs, 16, x, x, Int16), fs, x, x)
            # A core that narrows with saturation does so wherever it narrows.
            fs = ((x, y) -> clamp(x, Int16), (x, y) -> x % Int16)
            @test on_core(fs, 16, x, x, Int16)[2] == clamp.(x, Int16)
            x[1:2] .= (Int32(-16777216), Int32(16777215))
            @test only(on_core(((x, y) -> Vec{16, Float32}(x),), 16, x, x, Float32)) == Float32.(x)
        end

        @testset "scalar signs, shifts and comparisons" begin
            fs = (
                (x, y) -> -x, (x, y) -> abs(x), (x, y) -> copysign(x, y), (x, y) -> max(x, y), (x, y) -> min(x, y),
                (x, y) -> ifelse(x < y, x, 2y), (x, y) -> ifelse(x <= y, 2x, y), (x, y) -> muladd(x, y, x),
            )
            x, y = c[1:16], d[1:16]
            got = on_core(fs, nothing, x, y)
            @test agrees(got[1:7], fs[1:7], x, y)
            @test isapprox(got[8], fs[8].(x, y); nans = true)
            x, y = BFloat16.(x), BFloat16.(y)
            fs = ((x, y) -> -x, (x, y) -> abs(x), (x, y) -> ifelse(x < y, x, y), (x, y) -> ifelse(x == y, x, -y))
            got = on_core(fs, nothing, x, y)
            @test agrees(got, fs, x, y)
            x, y = rand(rng, Int32, 16), rand(rng, Int32(0):Int32(40), 16)
            fs = (
                (x, y) -> -x, (x, y) -> abs(x), (x, y) -> flipsign(y, x), (x, y) -> x << (y % UInt32),
                (x, y) -> x >> (y % UInt32), (x, y) -> x >>> (y % UInt32), (x, y) -> xor(x << 3, x >> 5),
                (x, y) -> count_ones(x) % Int32 + leading_zeros(y) % Int32 + trailing_zeros(x) % Int32,
            )
            got = on_core(fs, nothing, x, y)
            @test agrees(got, fs, x, y)
        end
    end

    @testset "one core on the NPU" begin
        @testset "subtracting a widened vector" begin
            # Small integers, so that every difference is exact.
            a = Float32[3i - 20 for i in 1:16]
            b = BFloat16[7 - i for i in 1:16]
            c = run_on_core(widened_difference!, a, b, Tile{Float32, Tuple{16}})
            @test c == a .- Float32.(b)
        end

        @testset "narrowing saturates and rounds halves upwards" begin
            a = Int32[-1000, -514, -513, -512, -6, -2, -1, 0, 1, 2, 5, 6, 506, 509, 510, 1000]
            a = repeat(a, 4)
            c = run_on_core(narrows_one!, a, a, Tile{Int8, Tuple{64}})
            @test c == [IRON.shift_round_saturate(Int8, x, 2) for x in a]
            @test extrema(c) == (-128, 127)
        end

        @testset "BFloat16 lanes compare as numbers" begin
            # Signed zeros and NaNs among ordinary values.
            x = BFloat16[0.0, -0.0, -0.0, 0.0, -0.0, NaN, 1.0, NaN, -1.5, 2.0, 3.0, -3.0, 0.5, -0.0, 0.0, 7.0]
            y = BFloat16[-0.0, 0.0, -0.0, 0.0, 1.0, 1.0, NaN, NaN, -1.5, 3.0, 2.0, -2.0, 0.5, -1.0, -1.0, 7.0]
            for N in (16, 32)
                a, b = repeat(x, N ÷ 16), repeat(y, N ÷ 16)
                c = run_on_core(orders!, a, b, Tile{BFloat16, Tuple{N}})
                @test c == BFloat16.(2 .* (a .< b) .+ (a .== b))
            end
        end

        @testset "right shifts of signed lanes" begin
            rng = Xoshiro(3)
            for (T, N) in ((Int8, 64), (Int16, 32), (Int32, 16))
                a, b = rand(rng, T, N), rand(rng, T, N)
                a[1:4] .= (typemin(T), typemax(T), T(-1), T(7))
                c = run_on_core(shifted_right!, a, b, Tile{T, Tuple{N}})
                @test c == @. xor(a >> 3, b >> 1)
            end
        end
    end
end

if npu_present()
    @testset "on the NPU" begin
        rng = Xoshiro(7)
        # Small integers, so that every product and sum is exact in `Float32` and
        # in `BFloat16` and the results are compared for equality.
        ints(dims...) = BFloat16.(rand(rng, -4:4, dims...))
        exact(x) = Float32.(Float64.(x))
        quiet(f) = redirect_stdio(f; stdout = devnull, stderr = devnull)
        matmul_plans() = [p for p in values(PLANS) if p isa MatMulPlan]
        generic_plans() = count(p -> p.header !== nothing, matmul_plans())
        designs() = length(unique(IRON.design, matmul_plans()))
        stand_ins() = sum(p -> length(p.inputs) + length(p.outputs), matmul_plans())
        # The statements that `f()` queues, without running them.
        function queued(f)
            storage = task_local_storage()
            storage[IRON.PENDING_KEY] = IRON.Statement[]
            try
                f()
                return copy(storage[IRON.PENDING_KEY])
            finally
                delete!(storage, IRON.PENDING_KEY)
            end
        end

        @testset "another sequence on a compiled design" begin
            words(n) = Tile{Int32, Tuple{n}}
            function add_one_tile(a, b)
                for i in 1:256
                    b[i] = a[i] + Int32(1)
                end
                return nothing
            end
            function program(n)
                of_in, of_out = ObjectFifo{words(256)}("in"), ObjectFifo{words(256)}("out")
                rt = Runtime()
                start!(rt, Worker(add_one_tile, [consumer(of_in), producer(of_out)]))
                fill!(rt, producer(of_in), 1)
                drain!(rt, consumer(of_out), 2)
                return Program(npu2, rt, [words(n), words(n)])
            end
            compiled = quiet(() -> IRON.compile(program(256); checkpoint = true))
            for n in (256, 1024, 4096)
                sequence = quiet(() -> IRON.instructions(compiled, program(n)))
                x = NPUArray(rand(rng, Int32(-100):Int32(100), n))
                y = NPUArray(zeros(Int32, n))
                IRON.run!(sequence, x, y)
                @test Array(y) == Array(x) .+ Int32(1)
            end
            # Closing the design releases the instruction buffers of its
            # sequences with its own, and a sequence opens it again.
            sequence = quiet(() -> IRON.instructions(compiled, program(1024)))
            x, y = NPUArray(rand(rng, Int32(-100):Int32(100), 1024)), NPUArray(zeros(Int32, 1024))
            IRON.run!(sequence, x, y)
            @test sequence.instr_bo !== nothing
            @test any(w -> w.value === sequence, compiled.sequences)
            IRON.close_design!(compiled)
            @test sequence.instr_bo === nothing && sequence.kernel === nothing
            @test isempty(compiled.sequences) && compiled.kernel === nothing
            fill!(y, 0)
            IRON.run!(sequence, x, y)
            @test Array(y) == Array(x) .+ Int32(1)
            @test sequence.instr_bo !== nothing && length(compiled.sequences) == 1
            IRON.close_design!(compiled)
        end

        @testset "plain products of any size" begin
            IRON.empty_plans!()
            # Whole tiles, columns and rows that are not, the smallest sizes, odd
            # sizes that take stand-ins, very tall and very wide ones, and more
            # rows than one pass over the array takes.
            shapes = [
                (64, 64, 64), (130, 700, 300), (16, 64, 16), (18, 66, 19), (63, 65, 33), (10, 64, 100),
                (2050, 64, 20), (16, 64, 4100), (1100, 130, 257), (62, 64, 63),
            ]
            for (M, K, N) in shapes
                A, B = ints(M, K), ints(K, N)
                C = quiet(() -> NPUArray(A) * NPUArray(B))
                @test Array(C) == exact(A) * exact(B)
            end
            @test generic_plans() == length(shapes)
            # Sizes with the same tiles share a design.
            @test designs() < length(shapes)
            # Each size has a design of its own with the shape-generic ones off,
            # and the same result.
            try
                IRON.SHAPE_GENERIC[] = false
                A, B = ints(130, 700), ints(700, 300)
                C = quiet(() -> NPUArray(A) * NPUArray(B))
                @test Array(C) == exact(A) * exact(B)
                @test generic_plans() == length(shapes)
            finally
                IRON.SHAPE_GENERIC[] = true
            end
        end

        @testset "fused products of any size" begin
            IRON.empty_plans!()
            for (M, K, N) in [(512, 784, 1024), (130, 700, 300), (100, 130, 77), (16, 64, 16), (33, 65, 127)]
                A, B, v = ints(M, K), ints(K, N), ints(M)
                a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
                expected = max.(exact(A) * exact(B) .+ exact(v), 0)
                c = quiet(() -> @fuse relu.(a * b .+ bias))
                @test Array(c) == expected
                h = quiet(() -> @fuse BFloat16.(relu.(a * b .+ bias)))
                @test Array(h) == BFloat16.(expected)
                # A number that the cores take at run time: another value is the
                # same launch.
                for x in (0.5f0, -1.7f0)
                    s = quiet(() -> @fuse x .* (a * b))
                    @test Array(s) ≈ x .* (exact(A) * exact(B))
                end
            end
            @test generic_plans() == length(matmul_plans()) == 15
            # The softmax of columns that a tile holds.
            for (M, K, N) in [(10, 512, 1000), (64, 100, 77), (3, 70, 16)]
                A, B, v = ints(M, K) ./ BFloat16(8), ints(K, N) ./ BFloat16(8), ints(M)
                a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
                p = quiet(() -> @fuse softmax(a * b .+ bias; dims = 1))
                @test isapprox(Array(p), softmax(exact(A) * exact(B) .+ exact(v); dims = 1); rtol = 1.0e-4, atol = 1.0e-7)
            end
            @test generic_plans() == length(matmul_plans()) == 18
        end

        @testset "networks of any size" begin
            IRON.empty_plans!()
            @fuse function network(x, W1, b1, W2, b2, W3, b3)
                h1 = BFloat16.(relu.(W1 * x .+ b1))
                h2 = BFloat16.(relu.(W2 * h1 .+ b2))
                return softmax(W3 * h2 .+ b3; dims = 1)
            end
            for (d0, d1, d2, d3, N) in [(784, 512, 512, 10, 1024), (100, 512, 256, 10, 300), (784, 300, 100, 10, 1000), (66, 130, 258, 7, 50)]
                X = ints(d0, N)
                W = [BFloat16.(rand(rng, -2:2, o, i)) ./ BFloat16(16) for (o, i) in ((d1, d0), (d2, d1), (d3, d2))]
                b = [ints(o) ./ BFloat16(4) for o in (d1, d2, d3)]
                arrays = map(NPUArray, (X, W[1], b[1], W[2], b[2], W[3], b[3]))
                p = quiet(() -> network(arrays...))
                expected = network(map(exact, (X, W[1], b[1], W[2], b[2], W[3], b[3]))...)
                @test isapprox(Array(p), expected; rtol = 5.0e-2, atol = 1.0e-3)
                @test all(x -> isapprox(x, 1; atol = 1.0e-5), sum(Array(p); dims = 1))
            end
            # Every network was one launch on a shape-generic design, and the
            # first two, whose layers have the same tiles, shared theirs.
            @test generic_plans() == length(matmul_plans()) == 4
            @test designs() <= 3
            IRON.empty_plans!()
        end

        @testset "Int8 products of any size" begin
            IRON.empty_plans!()
            small(T, dims...) = rand(rng, T(-9):T(9), dims...)
            layer(A, B, v, shift; f = relu) = shift_round_saturate.(Int8, f.(Int32.(A) * Int32.(B) .+ v), shift)
            # Rows, `K` and columns that are not whole tiles; a last tile along
            # `K` that the host fills up; fewer than four tiles of columns; and
            # sizes that are not whole 32-bit words, which take stand-ins.
            shapes = [(132, 700, 300), (100, 132, 77), (20, 40, 100), (96, 70, 33)]
            for (M, K, N) in shapes
                A, B, v = small(Int8, M, K), small(Int8, K, N), small(Int32, M)
                a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
                h = quiet(() -> @fuse shift_round_saturate.(Int8, relu.(a * b .+ bias), 3))
                @test Array(h) == layer(A, B, v, 3)
            end
            A, B = small(Int8, 132, 700), small(Int8, 700, 300)
            @test Array(quiet(() -> NPUArray(A) * NPUArray(B))) == Int32.(A) * Int32.(B)
            @test generic_plans() == length(matmul_plans()) == length(shapes) + 1
            @test stand_ins() == 2
            # A network whose layers are not whole tiles is one launch.
            IRON.empty_plans!()
            @fuse function quantized(x, W1, b1, W2, b2, W3, b3, shift)
                h1 = shift_round_saturate.(Int8, relu.(W1 * x .+ b1), shift)
                h2 = shift_round_saturate.(Int8, relu.(W2 * h1 .+ b2), shift)
                return shift_round_saturate.(Int8, W3 * h2 .+ b3, shift)
            end
            X = small(Int8, 784, 1000)
            W = [small(Int8, o, i) for (o, i) in ((300, 784), (100, 300), (10, 100))]
            b = [small(Int32, o) for o in (300, 100, 10)]
            y = quiet(() -> quantized(map(NPUArray, (X, W[1], b[1], W[2], b[2], W[3], b[3]))..., 7))
            expected = layer(W[3], layer(W[2], layer(W[1], X, b[1], 7), b[2], 7), b[3], 7; f = identity)
            @test Array(y) == expected
            @test generic_plans() == length(matmul_plans()) == 1
            # If the design of the three layers did not fit its cores, which is
            # what `generic_design` then holds for its kind, the launch has no
            # plan, as no design made for the sizes takes the layers together.
            # The run that was scheduled as that launch is scheduled again: the
            # first two layers on the shape-generic design of two, then the last.
            arrays = map(NPUArray, (X, W[1], b[1], W[2], b[2], W[3], b[3]))
            launch = only(last(IRON.schedule(queued(() -> quantized(arrays..., 7)))))
            layout = first(IRON.generic_layout(launch.stages))
            kind = IRON.generic_kind(layout; cols = IRON.generic_cols(layout.stages), header = IRON.buffers(layout) + 1)
            IRON.empty_plans!()
            scheduled = last(IRON.schedule(queued(() -> quantized(arrays..., 7))))
            @test only(scheduled).statements == 1:3
            IRON.GENERIC_DESIGNS[kind] = nothing
            y = quiet(() -> quantized(arrays..., 7))
            @test Array(y) == expected
            @test generic_plans() == length(matmul_plans()) == 2
            @test [l.statements for l in last(IRON.schedule(queued(() -> quantized(arrays..., 7))))] == [1:2, 3:3]
            IRON.empty_plans!()
        end

        @testset "right shifts in fused functions" begin
            IRON.empty_plans!()
            small(T, dims...) = rand(Xoshiro(11), T(-9):T(9), dims...)
            A, B, v = small(Int8, 132, 700), small(Int8, 700, 300), small(Int32, 132)
            a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
            shifted = halved.(Int32.(A) * Int32.(B) .+ v)
            # With and without the narrowing that sets the rounding of the cores.
            h = quiet(() -> @fuse shift_round_saturate.(Int8, halved.(a * b .+ bias), 3))
            @test Array(h) == shift_round_saturate.(Int8, shifted, 3)
            h = quiet(() -> @fuse halved.(a * b .+ bias))
            @test Array(h) == shifted
            IRON.empty_plans!()
        end

        @testset "functions of numbers in fused functions" begin
            IRON.empty_plans!()
            A, B, v = ints(16, 64) ./ BFloat16(8), ints(64, 16) ./ BFloat16(4), ints(16) ./ BFloat16(2)
            a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
            product = exact(A) * exact(B) .+ exact(v)
            # Exact for these values, which are eighths.
            for f in (squared, x -> abs(x) - x^3, x -> clamp(x, -1, 0.5f0), x -> round(4x) + floor(x), x -> ifelse(x < 0.25f0, -x, x), x -> copysign(x + 1, x))
                c = quiet(() -> @fuse f.(a * b .+ bias))
                @test Array(c) == f.(product)
            end
            for f in (tanh, NNlib.sigmoid, x -> sqrt(abs(x)) / (abs(x) + 1), gelu_like, x -> exp2(x) * IRON.inverse_sqrt(abs2(x) + 1))
                c = quiet(() -> @fuse f.(a * b .+ bias))
                @test isapprox(Array(c), Float32.(f.(Float64.(product))); rtol = 1.0e-4, atol = 1.0e-5)
            end
            h = quiet(() -> @fuse BFloat16.(squared.(a * b .+ bias)))
            @test Array(h) == BFloat16.(squared.(product))

            small(T, dims...) = rand(Xoshiro(12), T(-9):T(9), dims...)
            A, B, v = small(Int8, 16, 64), small(Int8, 64, 16), small(Int32, 16)
            a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
            product = Int32.(A) * Int32.(B) .+ v
            for f in (squared, x -> abs(x) - sign(x), x -> ifelse(x <= Int32(3), -x, x * Int32(3)), x -> clamp(~x, Int32(-20), Int32(30)) << 1)
                c = quiet(() -> @fuse f.(a * b .+ bias))
                @test Array(c) == f.(product)
            end
            c = quiet(() -> @fuse shift_round_saturate.(Int8, squared.(a * b .+ bias), 5))
            @test Array(c) == shift_round_saturate.(Int8, squared.(product), 5)
            IRON.empty_plans!()
        end

        @testset "destinations of another element type" begin
            # A destination of `BFloat16` stores what the expression computes
            # converted, in the cores: with a function, without one, by `mul!`,
            # and of a convolution.
            IRON.empty_plans!()
            A, B, v = ints(130, 700), ints(700, 300), ints(130)
            a, b, bias = NPUArray(A), NPUArray(B), NPUArray(v)
            product = exact(A) * exact(B)
            h = NPUArray{BFloat16}(undef, 130, 300)
            quiet(() -> @fuse h .= relu.(a * b .+ bias))
            @test Array(h) == BFloat16.(max.(product .+ exact(v), 0))
            quiet(() -> @fuse h .= a * b)
            @test Array(h) == BFloat16.(product)
            fill!(h, zero(BFloat16))
            quiet(() -> mul!(h, a, b))
            @test Array(h) == BFloat16.(product)
            # Three launches of two kinds: the conversion alone is one function.
            @test generic_plans() == length(matmul_plans()) == 2
            x, w = ints(16, 16, 1, 8), ints(5, 5, 1, 6)
            y = NPUArray{BFloat16}(undef, 12, 12, 6, 8)
            quiet(() -> @fuse y .= conv(NPUArray(x), NPUArray(w)))
            @test Array(y) == BFloat16.(conv(exact(x), exact(w)))
            IRON.empty_plans!()
        end

        @testset "operands in lower precision of any size" begin
            IRON.empty_plans!()
            F6 = Microfloats.Float6_E2M3FN
            kinds = [
                W -> NPUArray(Microfloats.Float8_E4M3FN.(W)),
                W -> IRON.QuantizedMatrix{Packed{F6}}(F6.(W)),
                W -> IRON.QuantizedMatrix{MX{F6}}(W),
            ]
            for make in kinds
                # Rows that are not whole bands, which the last band stores as
                # the last 64 rows, and `K` and columns that are not whole tiles.
                W, X, v = Float32.(rand(rng, -2:2, 160, 144)), ints(144, 300), ints(160)
                a, x, bias = make(W), NPUArray(X), NPUArray(v)
                # For these values the matrix holds what it was given.
                @test Float32.(Array(a)) == W
                h = quiet(() -> @fuse BFloat16.(relu.(a * x .+ bias)))
                @test Array(h) == BFloat16.(max.(W * exact(X) .+ exact(v), 0))
                W, X = Float32.(rand(rng, -2:2, 96, 64)), ints(64, 16)
                @test Array(quiet(() -> make(W) * NPUArray(X))) == W * exact(X)
            end
            @test generic_plans() == length(matmul_plans()) == 2 * length(kinds)
            # No matrix was copied to a padded buffer.
            @test stand_ins() == 0
            IRON.empty_plans!()
        end

        @testset "launches of a run on one design" begin
            # Three layers on MX weights are a launch each. The first two
            # differ only in the columns of cores they need and run on the
            # design of the first; the second alone has a design of its own.
            IRON.empty_plans!()
            F6 = Microfloats.Float6_E2M3FN
            mx(W) = IRON.QuantizedMatrix{MX{F6}}(W)
            Ws = [Float32.(rand(rng, -2:2, o, i)) for (o, i) in ((300, 784), (100, 300), (10, 100))]
            X, vs = ints(784, 1000), [ints(o) for o in (300, 100, 10)]
            w, b, x = map(mx, Ws), map(NPUArray, vs), NPUArray(X)
            h1, h2, y = (NPUArray{BFloat16}(undef, o, 1000) for o in (300, 100, 10))
            quiet() do
                @fuse begin
                    h1 .= BFloat16.(relu.(w[1] * x .+ b[1]))
                    h2 .= BFloat16.(relu.(w[2] * h1 .+ b[2]))
                    y .= BFloat16.(w[3] * h2 .+ b[3])
                end
            end
            # Each layer against the host's on what the layer before it
            # stored, to a step of `BFloat16`: the cores round a sum halfway
            # between two of them to either.
            held = [Float32.(Array(a)) for a in w]
            near(got, want) = all(abs.(Float32.(Array(got)) .- want) .<= abs.(want) ./ 128 .+ 1.0f-5 * maximum(abs, want))
            layer(i, input; f = identity) = f.(held[i] * Float32.(Array(input)) .+ exact(vs[i]))
            @test near(h1, layer(1, x; f = v -> max(v, 0)))
            @test near(h2, layer(2, h1; f = v -> max(v, 0)))
            @test near(y, layer(3, h2))
            @test length(matmul_plans()) == 3
            @test length(unique(IRON.design, matmul_plans())) == 2
            alone = quiet(() -> @fuse BFloat16.(relu.(w[2] * h1 .+ b[2])))
            @test Array(alone) == Array(h2)
            @test length(unique(IRON.design, matmul_plans())) == 3
            IRON.empty_plans!()
        end

        @testset "stages that read what their run stores" begin
            IRON.empty_plans!()
            # A product that reads a `reshape` of what the one before it
            # stores, from a padded stand-in (50 rows along `K`) and where it
            # is (64).
            for M in (50, 64)
                W1, X, W2 = ints(M, 64), ints(64, 256), ints(32, M)
                w1, x, w2 = map(NPUArray, (W1, X, W2))
                h, y = NPUArray{BFloat16}(undef, M, 256), NPUArray{Float32}(undef, 32, 256)
                quiet() do
                    @fuse begin
                        h .= w1 * x
                        y .= w2 * reshape(h, :, size(h, 2))
                    end
                end
                H = BFloat16.(exact(W1) * exact(X))
                @test Array(h) == H
                @test Array(y) == exact(W2) * exact(H)
                @test length(matmul_plans()) == (M == 50 ? 2 : 1)
                IRON.empty_plans!()
            end
            # A batch of one image, run as one of four on stand-ins: the first
            # convolution reads the array that the second stores.
            A0, V1, V2 = ints(12, 12, 1, 1), ints(1, 1, 1, 4), ints(1, 1, 4, 1)
            a, v1, v2 = map(NPUArray, (A0, V1, V2))
            b = NPUArray{BFloat16}(undef, 12, 12, 4, 1)
            quiet() do
                @fuse begin
                    b .= BFloat16.(conv(a, v1))
                    a .= BFloat16.(conv(b, v2))
                end
            end
            B = BFloat16.(conv(exact(A0), exact(V1)))
            @test Array(b) == B
            @test Array(a) == BFloat16.(conv(exact(B), exact(V2)))
            @test only(p for p in values(PLANS) if p isa IRON.ConvPlan).padded !== nothing
            # Kernels that the convolution before computes.
            X0, U, I0 = ints(3, 3, 1, 4), ints(1, 1, 1, 2), ints(8, 8, 2, 4)
            x0, u, images = map(NPUArray, (X0, U, I0))
            k, y = NPUArray{BFloat16}(undef, 3, 3, 2, 4), NPUArray{BFloat16}(undef, 6, 6, 4, 4)
            quiet() do
                @fuse begin
                    k .= BFloat16.(conv(x0, u))
                    y .= BFloat16.(conv(images, k))
                end
            end
            K = BFloat16.(conv(exact(X0), exact(U)))
            @test Array(k) == K
            @test Array(y) == BFloat16.(conv(exact(I0), exact(K)))
            IRON.empty_plans!()
        end

        @testset "tasks that need the same new design" begin
            # Each of them plans the launch and runs it: there is one plan in
            # the end, and the launches run one after another. That a build is
            # made once while tasks wait for it is tested on the host, where
            # it can be held back ("plans and designs made by several tasks").
            IRON.empty_plans!()
            A, B = ints(96, 128), ints(128, 48)
            a, b = NPUArray(A), NPUArray(B)
            products = quiet() do
                map(fetch, [Threads.@spawn Array(a * b) for _ in 1:4])
            end
            @test all(==(exact(A) * exact(B)), products)
            @test length(matmul_plans()) == 1
            IRON.empty_plans!()
        end

        @testset "convolutions of batches of any size" begin
            lenet(x, w1, b1, w2, b2) = @fuse begin
                h = BFloat16.(maxpool(relu.(conv(x, w1) .+ b1), (2, 2)))
                BFloat16.(maxpool(relu.(conv(h, w2) .+ b2), (2, 2)))
            end
            weights = (ints(5, 5, 1, 6), ints(1, 1, 6), ints(5, 5, 6, 4) ./ BFloat16(8), ints(1, 1, 4))
            on_npu = map(NPUArray, weights)
            # Small integers: the first convolution is exact, the second takes
            # its rounded results and is compared within their precision.
            batches = (1, 2, 3, 4, 5, 7, 8, 30, 33, 100, 257, 1000)
            for N in batches
                x = ints(16, 16, 1, N)
                y = quiet(() -> lenet(NPUArray(x), on_npu...))
                @test isapprox(Array(y), lenet(exact(x), map(exact, weights)...); rtol = 2.0e-2, atol = 1.0e-2)
                plain = quiet(() -> conv(NPUArray(x), on_npu[1]))
                @test Array(plain) == conv(exact(x), exact(weights[1]))
            end
            # A plan for every batch. The plain convolutions share a design, and
            # so do the batches of each number of images that the cores take of
            # the two fused ones at a time: 1, 2, 4 and, from 32 images on, 8.
            @test count(p -> p isa ConvPlan, values(PLANS)) == 2 * length(batches)
            @test length(IRON.CONV_DESIGNS) == 5
            # The batches of 1, 2 and 3 images of the two fused convolutions ran
            # as batches of 4, on stand-ins of the images and the two results.
            stood_in = [p for p in values(PLANS) if p isa ConvPlan && p.padded !== nothing]
            @test length(stood_in) == 3
            @test all(p -> length.(p.padded) == [4 * 16 * 16, 4 * 6 * 6 * 6, 4 * 4], stood_in)
            # A core takes two images at a time where one is not whole 32-bit
            # words.
            odd, kernels = ints(5, 5, 1, 10), ints(2, 2, 1, 3)
            @test Array(quiet(() -> conv(NPUArray(odd), NPUArray(kernels)))) == conv(exact(odd), exact(kernels))
            @test_throws "an even number at a time" conv(NPUArray(odd[:, :, :, 1:3]), NPUArray(kernels))
            IRON.empty_plans!()
            @test isempty(PLANS) && isempty(IRON.CONV_DESIGNS)
        end
    end
else
    @info "No NPU here: the tests that run on one are skipped"
end
