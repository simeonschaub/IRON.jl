# `IRON.stream_time`, the default estimate of a stage, against the time that
# launches of tile kernels of one's own take on the NPU: kernels that copy,
# that compute little and much for an element, and that read two arrays, at
# several sizes.
#   stream_time.jl build   NPU hidden: builds the designs, launches nothing
#   stream_time.jl npu     measures (make the file QUIET for it)
# A second argument names the one kernel to run.
using IRON, BFloat16s, Printf, Statistics
import IRON.NPUTile as nt
const MODE = get(ARGS, 1, "build")
if MODE == "build"
    isdir("/dev/accel") && !isempty(readdir("/dev/accel")) && error("hide the device from this process: it would be opened")
    @eval IRON begin
        _npu_empty(::Type{T}, dims::Dims{N}) where {T, N} = NPUArray{T, N}(nothing, zeros(T, dims))
        function launch_design!(
                c::CompiledProgram, arrays::Vector{Any}, writes::AbstractVector{Bool}, reads::AbstractVector{Bool};
                sync::Bool = false, async::Bool = true, reason::AbstractString = LAUNCH_FAILED,
            )
            check_host_access()
            return nothing
        end
        function run_sequence!(
                s::Sequence, arrays::AbstractVector, writes::AbstractVector{Bool}, reads::AbstractVector{Bool};
                sync::Bool = false, async::Bool = true, reason::AbstractString = LAUNCH_FAILED,
            )
            check_host_access()
            return nothing
        end
    end
end

# Every tile of a column of the grid, as `IRON.elementwise!` walks them.
function copy!(y, x, tiles)
    j = nt.bid(1)
    for i in 1:nt.num_tiles(x, 1, tiles)
        nt.store(y, (i, j), nt.load(x, (i, j), tiles))
    end
    return nothing
end
function scale!(y, x, tiles)
    j = nt.bid(1)
    for i in 1:nt.num_tiles(x, 1, tiles)
        nt.store(y, (i, j), BFloat16.(Float32.(nt.load(x, (i, j), tiles)) .* 2.0f0))
    end
    return nothing
end
# Twelve multiplications and additions for an element.
function polynomial!(y, x, tiles)
    j = nt.bid(1)
    for i in 1:nt.num_tiles(x, 1, tiles)
        t = Float32.(nt.load(x, (i, j), tiles))
        p = t .* 0.5f0 .+ 0.25f0
        p = p .* t .+ 0.125f0
        p = p .* t .+ 0.5f0
        p = p .* t .+ 0.25f0
        p = p .* t .+ 0.125f0
        p = p .* t .+ 1.0f0
        nt.store(y, (i, j), BFloat16.(p))
    end
    return nothing
end
function added!(y, a, b, tiles)
    j = nt.bid(1)
    for i in 1:nt.num_tiles(a, 1, tiles)
        nt.store(y, (i, j), BFloat16.(Float32.(nt.load(a, (i, j), tiles)) .+ Float32.(nt.load(b, (i, j), tiles))))
    end
    return nothing
end

# Kernels that the estimate was not fitted to: three arrays read, and
# `Float32` narrowed, which sends twice the bytes that it receives.
function mixed!(y, a, b, c, tiles)
    j = nt.bid(1)
    for i in 1:nt.num_tiles(a, 1, tiles)
        product = Float32.(nt.load(b, (i, j), tiles)) .* Float32.(nt.load(c, (i, j), tiles))
        nt.store(y, (i, j), BFloat16.(Float32.(nt.load(a, (i, j), tiles)) .+ product))
    end
    return nothing
end
function narrow!(y, x, tiles)
    j = nt.bid(1)
    for i in 1:nt.num_tiles(x, 1, tiles)
        nt.store(y, (i, j), BFloat16.(nt.load(x, (i, j), tiles)))
    end
    return nothing
end

host(T, dims...) = T.(rand(Float32, dims...) .- 0.5f0)
const FITTED = ((64, 256), (64, 4096), (256, 4096), (1024, 4096))
# Grids of 128 and 512, and of 2 and 8: few columns of the array.
const CHECKED = ((128, 2048), (512, 8192), (4096, 32), (4096, 128))
const KERNELS = (
    ("copy", copy!, (BFloat16,), x -> x, FITTED),
    ("scale", scale!, (BFloat16,), x -> BFloat16.(Float32.(x) .* 2.0f0), FITTED),
    ("polynomial", polynomial!, (BFloat16,), nothing, FITTED),
    ("added", added!, (BFloat16, BFloat16), (a, b) -> BFloat16.(Float32.(a) .+ Float32.(b)), FITTED),
    ("mixed", mixed!, (BFloat16, BFloat16, BFloat16), nothing, CHECKED),
    ("narrow", narrow!, (Float32,), x -> BFloat16.(x), CHECKED),
)
const TILES = (64, 16)
const ONLY = get(ARGS, 2, "")

println("kernel       size          grid   estimate ms   measured ms (min, median)   measured / estimate   values")
for (name, kernel, types, reference, sizes) in KERNELS, (M, N) in sizes
    ONLY in ("", name) || continue
    given = [host(T, M, N) for T in types]
    arrays = map(NPUArray, given)
    y = NPUArray{BFloat16}(undef, M, N)
    grid = (cld(N, TILES[2]),)
    call = IRON.tile_call(kernel, (y, arrays..., nt.Constant(TILES)); grid)
    estimate = IRON.seconds(IRON.StageChoice(IRON.TileCall[call]), IRON.LaunchDesign(IRON.StageChoice[]))
    run() = IRON.@sync @npu grid = grid kernel(y, arrays..., nt.Constant(TILES))
    run()
    if MODE == "build"
        @printf("%-12s %4d x %-5d  %5d  %10.3f   built\n", name, M, N, grid[1], 1.0e3 * estimate)
        continue
    end
    values = reference === nothing ? "not compared" : (Array(y) == reference(given...) ? "equal" : "DIFFERENT")
    times = sort!([@elapsed(run()) for _ in 1:200])
    @printf(
        "%-12s %4d x %-5d  %5d  %10.3f   %8.3f %8.3f             %5.2f                 %s\n", name, M, N, grid[1],
        1.0e3 * estimate, 1.0e3 * times[1], 1.0e3 * median(times), times[1] / estimate, values,
    )
end
