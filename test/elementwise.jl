# The functions of numbers that a kernel calls: on single numbers, as the MLIR they
# are lowered to and as the host computes it. `npu.jl` runs them on a core.

# A kernel that stores `F` of the first element of its first tile.
struct Elementwise{F} end
(::Elementwise{F})(a, o) where {F} = (o[1] = F.instance(a[1]); nothing)

# The MLIR of that kernel for the function `f`, which captures nothing.
elementwise(f, ::Type{T}, ::Type{O} = T) where {T, O} =
    lower(Elementwise{typeof(f)}(), Tuple{Tile{T, Tuple{16}}, Tile{O, Tuple{16}}})

# A value that the core compiler sees as computed: it compiles some operations on
# what a kernel loaded that it cannot compile on what the kernel computed.
@inline computed(x::AbstractFloat) = x * one(x)
@inline computed(x) = x

# A kernel that calls each function of `Fs` with the elements of its two tiles,
# and stores their results one after another.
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

# Whether the results `got` are what the host gives for each function of `fs`:
# the same numbers, and a NaN where the host has one. A zero may have the other
# sign. The first element that differs is shown.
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

# The functions of single numbers that a kernel has, each of the type of its
# arguments, and two vectors of arguments for them.
const FLOAT_FUNCTIONS = (
    (x, y) -> -x, (x, y) -> abs(x), (x, y) -> copysign(x, y), (x, y) -> max(x, y), (x, y) -> min(x, y),
    (x, y) -> sign(x), (x, y) -> ifelse(x < y, x, 2y), (x, y) -> ifelse(x <= y, 2x, y), (x, y) -> ifelse(x == y, x, -y),
)
const FLOATS = Float32[0, -0.0, 1, -1, Inf, -Inf, NaN, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.0f38, -1.0f-30, 8388609]
const INTEGER_FUNCTIONS = (
    (x, y) -> -x, (x, y) -> abs(x), (x, y) -> sign(x), (x, y) -> flipsign(y, x), (x, y) -> x ÷ Int32(7), (x, y) -> x ÷ (y + Int32(1)), (x, y) -> x << (y % UInt32),
    (x, y) -> x >> (y % UInt32), (x, y) -> x >>> (y % UInt32), (x, y) -> xor(x << 3, x >> 5),
    (x, y) -> count_ones(x) % Int32 + leading_zeros(y) % Int32 + trailing_zeros(x) % Int32,
)
# The second are the counts of shifts, some of which are the width or more.
const INTEGERS = Int32[0, 1, -1, 7, -7, 123456, -123456, typemax(Int32), typemin(Int32), 2^30, -2^30, 85, -86, 6, 12, -300]
const COUNTS = Int32[0, 1, 2, 3, 5, 8, 31, 32, 33, 40, 31, 0, 30, 4, 16, 7]

# Julia's `Int` is an `index` in MLIR, unlike every other integer.
const INT_FUNCTIONS = ((x, y) -> Float32(Int(x)), (x, y) -> Float32(Int(unsafe_trunc(Int32, y)) + x), (x, y) -> Float32(Int(x) - 1) * y)

@testset "functions of single numbers" begin
    # The sign of a float is its highest bit.
    @test occursin(r"arith\.xori .*i32", elementwise(-, Float32))
    @test occursin(r"arith\.andi .*i32", elementwise(abs, Float32))
    @test occursin(r"arith\.xori .*i16", elementwise(-, BFloat16))
    ir = elementwise(x -> copysign(x, x - 1), Float32)
    @test occursin("arith.andi", ir) && occursin("arith.ori", ir)
    @test_throws "change of the sign of a Float64" elementwise(-, Float64)
    @test occursin("arith.cmpf olt", elementwise(x -> ifelse(x < 1.0f0, x, 2x), Float32))
    @test occursin("arith.cmpf ole", elementwise(x -> ifelse(x <= 1.0f0, x, 2x), Float32))
    @test occursin("arith.cmpf oeq", elementwise(x -> ifelse(x != 1.0f0, x, 2x), Float32))
    ir = elementwise(x -> max(x, 1.0f0) + min(x, 2.0f0), Float32)
    @test occursin("arith.cmpf", ir) && occursin("arith.select", ir)
    ir = elementwise(x -> muladd(x, x, x), Float32)
    @test occursin("arith.mulf", ir) && occursin("arith.addf", ir)

    @test occursin("arith.shrsi", elementwise(abs, Int32))
    # Not two comparisons that select one of three numbers, which Peano cannot compile.
    @test count("arith.cmpi", elementwise(sign, Int32)) == 2 && count("arith.constant", elementwise(sign, Int32)) == 3
    # A count that is not a literal may be the width or more, which MLIR leaves
    # undefined.
    ir = elementwise(x -> x << (x % UInt32), Int32)
    @test occursin("arith.shli", ir) && occursin("arith.cmpi ult", ir) && occursin("arith.select", ir)
    ir = elementwise(x -> x >> (x % UInt32), Int32)
    @test occursin("arith.shrsi", ir) && occursin("arith.cmpi ult", ir) && occursin("arith.select", ir)
    @test !occursin("arith.shli", elementwise(x -> x << 40, Int32))

    # `Int` goes through the 64-bit integer that it is.
    ir = elementwise(x -> Float32(Int(x)), Int32, Float32)
    @test occursin(r"arith\.index_cast .* : index to i64", ir) && occursin(r"arith\.sitofp .* : i64 to f32", ir)
    ir = elementwise(x -> unsafe_trunc(Int, x) % Int32, Float32, Int32)
    @test occursin(r"arith\.fptosi .* : f32 to i64", ir) && occursin(r"arith\.index_cast .* : i64 to index", ir)

    @testset "in the cores of a design" begin
        # Comparisons and sums of floats are calls of compiler-rt there.
        core(fs, T) = generate_mlir(
            kernel_program(OnElements{Tuple{map(typeof, fs)...}}(), Tile{T, Tuple{16}}, Tile{T, Tuple{16}}, Tile{T, Tuple{16 * length(fs)}})
        )
        ir = core(((x, y) -> ifelse(x < y, x, y), (x, y) -> max(x, y)), Float32)
        @test all(routine -> occursin("@$routine", ir), ("__ltsf2", "__eqsf2", "__nesf2")) && !occursin("arith.cmpf", ir)
        ir = core(((x, y) -> muladd(x, y, x),), Float32)
        @test occursin("@__addsf3", ir) && !occursin("arith.addf", ir)
        ir = core(((x, y) -> muladd(x, y, x),), BFloat16)
        @test occursin("@__addsf3", ir) && occursin("@__truncsfbf2", ir) && !occursin(r"arith\.(add|mul)f .* : bf16", ir)
        # Peano has no routine that converts a float to 64 bits.
        for T in (Float32, BFloat16)
            @test_throws "unsafe_trunc(Int32, x)" core(((x, y) -> y + (unsafe_trunc(Int, x) == 3),), T)
            @test occursin(r"arith\.fptosi .* : f32 to i32", core(((x, y) -> y + (unsafe_trunc(Int32, x) == 3),), T))
        end
    end

    @testset "computed on the host" begin
        function on_host(fs, a::Vector{S}, b::Vector{T}, ::Type{O} = S) where {S, T, O}
            n, out = length(a), zeros(O, length(fs) * length(a))
            kernel = OnElements{Tuple{map(typeof, fs)...}}()
            run_kernel(kernel, Tuple{Tile{S, Tuple{n}}, Tile{T, Tuple{n}}, Tile{O, Tuple{length(out)}}}, a, b, out)
            return [out[((j - 1) * n + 1):(j * n)] for j in eachindex(fs)]
        end
        x, y = FLOATS, reverse(FLOATS)
        @test agrees(on_host(FLOAT_FUNCTIONS, x, y), FLOAT_FUNCTIONS, x, y)
        # Of equal zeros `max` and `min` give the one that they give on the host.
        zeros1, zeros2 = Float32[0, -0.0, 0, -0.0], Float32[0, 0, -0.0, -0.0]
        @test isequal(on_host((max, min), zeros1, zeros2), [max.(zeros1, zeros2), min.(zeros1, zeros2)])
        @test agrees(on_host(INTEGER_FUNCTIONS, INTEGERS, COUNTS), INTEGER_FUNCTIONS, INTEGERS, COUNTS)
        x, y = INTEGERS, Float32.(COUNTS) .- 0.5f0
        @test agrees(on_host(INT_FUNCTIONS, x, y, Float32), INT_FUNCTIONS, x, y)
    end
end
