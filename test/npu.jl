# Tests that run designs on an NPU, each result against the host. They are skipped
# on a machine without one.

# Whether an NPU is there to run on: the accelerator device of the driver, unless
# `IRON_TEST_NPU=0` asks to leave it alone.
npu_present() = get(ENV, "IRON_TEST_NPU", "1") != "0" && isdir("/dev/accel") &&
    any(startswith("accel"), readdir("/dev/accel"))

# What one core running `kernel` on the tiles `a` and `b` leaves in its output
# tile, of type `C`.
function run_on_npu(kernel, a::Array, b::Array, ::Type{C}) where {C <: Tile}
    A, B = Tile{eltype(a), Tuple{size(a)...}}, Tile{eltype(b), Tuple{size(b)...}}
    compiled = redirect_stdio(; stdout = devnull, stderr = devnull) do
        IRON.compile(kernel_program(kernel, A, B, C))
    end
    c = NPUArray{eltype(C)}(undef, C)
    IRON.run!(compiled, NPUArray(a), NPUArray(b), c)
    IRON.close_design!(compiled)
    return Array(c)
end

if npu_present()
    @testset "on the NPU" begin
        @testset "subtracting a widened vector" begin
            # Small integers, so that every difference is exact.
            a = Float32[3i - 20 for i in 1:16]
            b = BFloat16[7 - i for i in 1:16]
            c = run_on_npu(subtracts_widened!, a, b, Tile{Float32, Tuple{16}})
            @test c == a .- Float32.(b)
        end
    end
end
