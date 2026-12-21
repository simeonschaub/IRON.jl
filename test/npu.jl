# Tests that run designs on an NPU, each result against the host. They are skipped
# on a machine without one.

# Whether an NPU is there to run on: the accelerator device of the driver, unless
# `IRON_TEST_NPU=0` asks to leave it alone.
npu_present() = get(ENV, "IRON_TEST_NPU", "1") != "0" && isdir("/dev/accel") &&
    any(startswith("accel"), readdir("/dev/accel"))

# What one core running `kernel` on the tiles `a` and `b` leaves in its output
# tile, of type `C`.
function run_on_npu(kernel, a::Array, b::Array, ::Type{C}; stack_size::Int = 1024) where {C <: Tile}
    A, B = Tile{eltype(a), Tuple{size(a)...}}, Tile{eltype(b), Tuple{size(b)...}}
    compiled = redirect_stdio(; stdout = devnull, stderr = devnull) do
        IRON.compile(kernel_program(kernel, A, B, C; stack_size))
    end
    c = NPUArray{eltype(C)}(undef, C)
    IRON.run!(compiled, NPUArray(a), NPUArray(b), c)
    IRON.close_design!(compiled)
    return Array(c)
end

# What a core gives for each function of `fs`, which capture nothing, of the
# elements of `a` and `b`, as elements of type `O`.
function on_core(fs::Tuple, a::Vector, b::Vector, ::Type{O} = eltype(a)) where {O}
    n = length(a)
    out = run_on_npu(OnElements{Tuple{map(typeof, fs)...}}(), a, b, Tile{O, Tuple{length(fs) * n}}; stack_size = 4096)
    return [out[((j - 1) * n + 1):(j * n)] for j in eachindex(fs)]
end

function narrows_one!(a::Tile{Int32, Tuple{64}}, b::Tile{Int32, Tuple{64}}, o::Tile{Int8, Tuple{64}})
    vstore!(vsrs(Vec{64, Int8}, vload(Vec{64, Int32}, a, 1), Int32(2)), o, 1)
    return nothing
end

# A range of run-time bounds, one with a step, and a `while` loop.
function sums_of_ranges!(a, b, o)
    m, n = Int(a[1]), Int(a[2])
    s = t = Int32(0)
    for i in m:n
        s += b[i]
    end
    for i in m:3:n
        t += b[i]
    end
    k, x = Int32(0), a[3]
    while x != Int32(1)
        x = x % Int32(2) == Int32(0) ? x >> 1 : Int32(3) * x + Int32(1)
        k += Int32(1)
    end
    o[1], o[2], o[3] = s, t, k
    return nothing
end

# 2 where `a < b`, 1 where `a == b` and 0 elsewhere.
function orders!(a::Tile{BFloat16, Tuple{N}}, b::Tile{BFloat16, Tuple{N}}, o::Tile{BFloat16, Tuple{N}}) where {N}
    V = Vec{N, BFloat16}
    x, y = vload(V, a, 1), vload(V, b, 1)
    vstore!(vselect(vlt(x, y), V(2), vselect(veq(x, y), V(1), V(0))), o, 1)
    return nothing
end

if npu_present()
    @testset "on the NPU" begin
        @testset "subtracting a widened vector" begin
            # Small integers: aligning either operand to the other drops no
            # bits, so the core's adder, which does not round correctly, is
            # exact. No difference is zero, which the adder gives as `+0.0`.
            a = Float32[3i - 20 for i in 1:16]
            b = BFloat16[7 - i for i in 1:16]
            c = run_on_npu(subtracts_widened!, a, b, Tile{Float32, Tuple{16}})
            @test c == a .- Float32.(b)
        end

        @testset "narrowing saturates and rounds halves upwards" begin
            a = Int32[-1000, -514, -513, -512, -6, -2, -1, 0, 1, 2, 5, 6, 506, 509, 510, 1000]
            a = repeat(a, 4)
            c = run_on_npu(narrows_one!, a, a, Tile{Int8, Tuple{64}})
            @test c == [shift_round_saturate(Int8, x, 2) for x in a]
            @test extrema(c) == (-128, 127)
        end

        @testset "BFloat16 lanes compare as numbers" begin
            # Signed zeros and NaNs among ordinary values.
            x = BFloat16[0.0, -0.0, -0.0, 0.0, -0.0, NaN, 1.0, NaN, -1.5, 2.0, 3.0, -3.0, 0.5, -0.0, 0.0, 7.0]
            y = BFloat16[-0.0, 0.0, -0.0, 0.0, 1.0, 1.0, NaN, NaN, -1.5, 3.0, 2.0, -2.0, 0.5, -1.0, -1.0, 7.0]
            for N in (16, 32)
                a, b = repeat(x, N ÷ 16), repeat(y, N ÷ 16)
                c = run_on_npu(orders!, a, b, Tile{BFloat16, Tuple{N}})
                @test c == BFloat16.(2 .* (a .< b) .+ (a .== b))
            end
        end

        @testset "loops with bounds of the data" begin
            b = collect(Int32, 1:16) .^ 2
            for (m, n, x) in ((2, 16, 27), (5, 5, 1), (9, 3, 6))
                got = run_on_npu(sums_of_ranges!, Int32[m; n; x; 4:16], b, Tile{Int32, Tuple{16}})
                want = zeros(Int32, 16)
                sums_of_ranges!(Int32[m; n; x; 4:16], b, want)
                @test got[1:3] == want[1:3]
            end
        end

        @testset "right shifts of signed lanes" begin
            rng = Xoshiro(3)
            for (T, N) in ((Int8, 64), (Int16, 32), (Int32, 16))
                a, b = rand(rng, T, N), rand(rng, T, N)
                a[1:4] .= (typemin(T), typemax(T), T(-1), T(7))
                c = run_on_npu(shifts_right!, a, b, Tile{T, Tuple{N}})
                @test c == @. xor(a >> 3, b >> 1)
            end
        end

        @testset "functions of single numbers" begin
            x, y = FLOATS, reverse(FLOATS)
            @test agrees(on_core(FLOAT_FUNCTIONS, x, y), FLOAT_FUNCTIONS, x, y)
            # The product and the sum are rounded one after the other, by software
            # routines that round correctly.
            rng = Xoshiro(5)
            x, y = 100 .* randn(rng, Float32, 256), randn(rng, Float32, 256)
            @test only(on_core(((x, y) -> muladd(x, y, x),), x, y)) == x .* y .+ x
            x, y = BFloat16.(FLOATS), BFloat16.(reverse(FLOATS))
            fs = ((x, y) -> -x, (x, y) -> abs(x), (x, y) -> ifelse(x < y, x, y), (x, y) -> ifelse(x == y, x, -y))
            @test agrees(on_core(fs, x, y), fs, x, y)
            x, y = INTEGERS, COUNTS
            @test agrees(on_core(INTEGER_FUNCTIONS, x, y), INTEGER_FUNCTIONS, x, y)
            x, y = INTEGERS, Float32.(COUNTS) .- 0.5f0
            @test agrees(on_core(INT_FUNCTIONS, x, y, Float32), INT_FUNCTIONS, x, y)
            x, y = BFloat16.(COUNTS), Float32.(INTEGERS)
            fs = ((x, y) -> Float32(Int(unsafe_trunc(Int32, x)) + 1),)
            @test agrees(on_core(fs, x, y, Float32), fs, x, y)
        end
    end
end
