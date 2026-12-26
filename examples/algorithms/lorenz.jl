# Many initial value problems at once: the Lorenz system for a parameter `rho`
# and a starting point of each trajectory, by the classical Runge-Kutta method
# of order 4, for a number of steps that the launch says.
#
# A grid point is a tile of trajectories. A core loads their states and
# parameters once, takes all the steps, and stores the states: nothing moves
# while it computes, so this is the kind of algorithm that the streams of the
# NPU cost least. The kernel is written with broadcasts only.
#
#     IRON_RUN=1 julia --project=examples -t 2 examples/algorithms/lorenz.jl

include(joinpath(@__DIR__, "common.jl"))

# The right-hand side, of tiles or of arrays.
@inline lorenz(x, y, z, sigma, rho, beta) = (sigma .* (y .- x), x .* (rho .- z) .- y, x .* y .- beta .* z)

# A step of length `h`; `half` is `h / 2` and `sixth` is `h / 6`.
@inline function rk4_step(x, y, z, sigma, rho, beta, h, half, sixth)
    k1x, k1y, k1z = lorenz(x, y, z, sigma, rho, beta)
    k2x, k2y, k2z = lorenz(x .+ half .* k1x, y .+ half .* k1y, z .+ half .* k1z, sigma, rho, beta)
    k3x, k3y, k3z = lorenz(x .+ half .* k2x, y .+ half .* k2y, z .+ half .* k2z, sigma, rho, beta)
    k4x, k4y, k4z = lorenz(x .+ h .* k3x, y .+ h .* k3y, z .+ h .* k3z, sigma, rho, beta)
    return (
        x .+ sixth .* (k1x .+ 2.0f0 .* (k2x .+ k3x) .+ k4x),
        y .+ sixth .* (k1y .+ 2.0f0 .* (k2y .+ k3y) .+ k4y),
        z .+ sixth .* (k1z .+ 2.0f0 .* (k2z .+ k3z) .+ k4z),
    )
end
# The operations of arithmetic of a step for a trajectory, as written above.
const STEP_OPERATIONS = 4 * 8 + 3 * 6 + 3 * 7

"""
    lorenz_rk4!(x1, y1, z1, x0, y0, z0, rho, sigma, beta, h, steps, tiles)

`steps` steps of length `h` of the trajectories that start at `x0`, `y0`, `z0`,
with a `rho` for each of them and one `sigma` and `beta` for all: a tile of
`tiles` trajectories to a grid point.
"""
function lorenz_rk4!(x1, y1, z1, x0, y0, z0, rho, sigma::Float32, beta::Float32, h::Float32, half::Float32, sixth::Float32, steps::Int, tiles)
    j = nt.bid(1)
    x, y, z = nt.load(x0, (1, j), tiles), nt.load(y0, (1, j), tiles), nt.load(z0, (1, j), tiles)
    r = nt.load(rho, (1, j), tiles)
    for _ in 1:steps
        x, y, z = rk4_step(x, y, z, sigma, r, beta, h, half, sixth)
    end
    nt.store(x1, (1, j), x)
    nt.store(y1, (1, j), y)
    nt.store(z1, (1, j), z)
    return nothing
end

# The host's version: the same steps for the trajectories of a column, a
# thread to a share of the columns.
function lorenz_host!(x1, y1, z1, x0, y0, z0, rho, sigma, beta, h, steps)
    Threads.@threads for c in axes(x0, 2)
        x, y, z, r = x0[:, c], y0[:, c], z0[:, c], rho[:, c]
        nx, ny, nz = similar(x), similar(y), similar(z)
        for _ in 1:steps
            lorenz_column!(nx, ny, nz, x, y, z, r, sigma, beta, h)
            x, nx, y, ny, z, nz = nx, x, ny, y, nz, z
        end
        x1[:, c], y1[:, c], z1[:, c] = x, y, z
    end
    return nothing
end
function lorenz_column!(nx, ny, nz, x, y, z, r, sigma, beta, h)
    half, sixth = h / 2, h / 6
    @inbounds @simd for i in eachindex(x)
        nx[i], ny[i], nz[i] = rk4_step(x[i], y[i], z[i], sigma, r[i], beta, h, half, sixth)
    end
    return nothing
end

function main(; rows = 16, columns = 512, tiles = (16, 16), steps = 200, h = 0.005f0)
    RUN || return println("lorenz: set IRON_RUN=1 to run it on the NPU")
    rng = Xoshiro(1)
    X0, Y0, Z0 = (10 .* rand(rng, Float32, rows, columns) .- 5 for _ in 1:3)
    RHO = 10 .+ 18 .* rand(rng, Float32, rows, columns)
    sigma, beta = 10.0f0, 8.0f0 / 3
    x0, y0, z0, rho = NPUArray.((X0, Y0, Z0, RHO))
    x1, y1, z1 = (NPUArray{Float32}(undef, rows, columns) for _ in 1:3)
    grid = (cld(columns, tiles[2]),)
    launch(n) = @npu grid = grid lorenz_rk4!(x1, y1, z1, x0, y0, z0, rho, sigma, beta, h, h / 2, h / 6, n, nt.Constant(tiles))
    REPORT && IRON.@device_code_tiles program = true grid = grid lorenz_rk4!(x1, y1, z1, x0, y0, z0, rho, sigma, beta, h, h / 2, h / 6, steps, nt.Constant(tiles))
    X1, Y1, Z1 = (similar(X0) for _ in 1:3)
    lorenz_host!(X1, Y1, Z1, X0, Y0, Z0, RHO, sigma, beta, h, steps)
    launch(steps)
    CHECK || return nothing
    # A product of `Float32` in a core is within a relative 3e-7 of the
    # host's, and the system amplifies a difference by about e in a unit of
    # time, so the states agree to a few digits after `steps * h = 1`.
    worst = maximum(maximum(abs.(Array(a) .- A)) for (a, A) in ((x1, X1), (y1, Y1), (z1, Z1)))
    scale = maximum(abs, Z1)
    @printf("lorenz: %d trajectories, %d steps: largest difference from the host %.2e of %.1f\n", rows * columns, steps, worst, scale)
    check(worst <= 2.0f-3 * scale, "lorenz: the NPU's trajectories differ from the host's")
    bytes = 7 * sizeof(Float32) * rows * columns
    for n in (steps, 10 * steps)
        A1, B1, C1 = (similar(X0) for _ in 1:3)
        total() = begin
            copyto!(x0, X0); copyto!(y0, Y0); copyto!(z0, Z0); copyto!(rho, RHO)
            launch(n)
            copyto!(A1, x1); copyto!(B1, y1); copyto!(C1, z1)
        end
        summarize(
            "lorenz $(rows * columns) x $n steps", timed(() -> launch(n); calls = 10), timed(total; calls = 10),
            timed_host(() -> lorenz_host!(X1, Y1, Z1, X0, Y0, Z0, RHO, sigma, beta, h, n); calls = 5);
            operations = STEP_OPERATIONS * n * rows * columns, bytes,
        )
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
