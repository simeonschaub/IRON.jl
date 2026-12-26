# What the examples of this directory share: how they are run, checked and timed.
#
# Each example is a tile kernel for an algorithm that is no matrix product, a
# plain Julia version of it for the host, a check of one against the other and
# times of both. An example runs only with `IRON_RUN=1`: its arrays are on the
# NPU.

using IRON
import IRON.NPUTile as nt
using BFloat16s: BFloat16
using Printf
using Random: Xoshiro

include(joinpath(@__DIR__, "..", "timing.jl"))

const RUN = get(ENV, "IRON_RUN", "0") == "1"
# `IRON_REPORT=1` prints what IRON derives from each kernel before it is launched.
const REPORT = get(ENV, "IRON_REPORT", "0") == "1"
# `IRON_CHECK=0` leaves out the comparisons with the host.
const CHECK = get(ENV, "IRON_CHECK", "1") == "1"

# Stop with `message` unless `ok`.
check(ok, message) = (ok || !CHECK) ? nothing : error(message)

# The time in ms of `calls` calls of `f` in a row, each waited for: the smallest
# and the median, after `warmup` seconds of calls.
timed(f; calls = 20, warmup = 0.5) = time_ms(f; calls, warmup, clock = npu_clock)

# The time in ms of `calls` calls of the host's `f`, the smallest and the median.
function timed_host(f; calls = 10)
    f()
    times = [1.0e3 * @elapsed(f()) for _ in 1:calls]
    return (min = minimum(times), median = median(times))
end

# A line of the table that every example prints: the time of a launch alone, of
# a launch with the arrays copied to the NPU's and the results back, and of the
# host's version, and the operations of arithmetic for each byte that moves
# between the host and the cores.
function summarize(name, launch, total, host; operations, bytes)
    @printf(
        "%-34s launch %8.3f ms  with copies %8.3f ms  host (%d threads) %8.3f ms  NPU/host %6.2f  %8.1f operations/byte  (%d MHz)\n",
        name, launch.min, total.min, Threads.nthreads(), host.min, total.min / host.min, operations / bytes, launch.clock,
    )
    return flush(stdout)
end
