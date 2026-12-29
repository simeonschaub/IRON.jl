# Timing for the examples: the NPU's clock, and the time of a call.

using Statistics: median

# The NPU's clock in MHz, as the driver reports it: it scales between about 1000
# and 1800 under load.
function npu_clock()
    io = try
        open("/dev/accel/accel0", "r+")
    catch
        return 0
    end
    buffer = zeros(UInt8, 48)
    request = Ref((UInt32(3), UInt32(48), UInt64(UInt(pointer(buffer)))))
    # The amdxdna driver's query of its clocks (`DRM_IOCTL_AMDXDNA_GET_INFO` for
    # `AMDXDNA_QUERY_CLOCK_METADATA`); the frequency of the array's clock is at
    # byte 40 of the answer.
    GC.@preserve buffer ccall(
        :ioctl, Cint, (Cint, Culong, Ptr{Cvoid}), reinterpret(Cint, fd(io)), 0xC0106447, request,
    )
    close(io)
    return Int(reinterpret(UInt32, buffer[41:44])[1])
end

# How much of each array is in large pages, such as "100% 0%", to print with a time:
# launches on large arrays take longer where the system had only small ones.
large_pages(arrays...) = join((string(round(Int, 100 * IRON.part_in_large_pages(a)), "%") for a in arrays), " ")

# The minimum and median time of `calls` calls of `f` and the launches they submit,
# in ms, and the clock at the minimum, after `warmup` seconds of calling it: the
# driver raises the NPU's clock under load.
function time_ms(f; calls = 20, warmup = 2.0, clock = () -> 0)
    start = time()
    while time() - start < warmup
        f()
    end
    times, clocks = Float64[], Int[]
    for _ in 1:calls
        push!(times, 1.0e3 * @elapsed IRON.@sync f())
        push!(clocks, clock())
    end
    return (min = minimum(times), median = median(times), clock = clocks[argmin(times)])
end
