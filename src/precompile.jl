# What a process compiles before its first launch, run while the package is
# precompiled so that the compiled code is kept with it: the launches of a plain
# product, of a layer with a fused function and of a softmax, which take the
# recording of expressions through the tile kernels of their stages, and the
# designs of networks of tile kernels with their runtime sequences. Nothing
# here uses a device or `aiecc`.

# What a layer's activation is to the cores: NNlib's `relu` of a `Vec`.
workload_activation(x) = max(x, zero(x))

# The planner as a process calls it: by a call that is not inferred with the
# workload. Inferred as part of a workload, `launches_of` and what it calls are
# kept as code of 100,000 and more edges each, with 270,000 more code
# instances in the package image: it had twice its size, and loading it as the
# first package took minutes (`test/latency.jl` looks for such code).
planned_launches_of(statements::Vector{Statement}) = invokelatest(launches_of, statements)::Vector{Launch}

# The sum of an element and its bias as the cores compute it. Written out,
# because `Float32 + BFloat16` is defined by BFloat16s, which this package does
# not load.
workload_bias(x::Vec{N, Float32}, b::Vec{N, BFloat16}) where {N} = x + Vec{N, Float32}(b)
workload_bias(x::Vec{N, Int32}, b::Vec{N, Int32}) where {N} = x + b

function precompile_workload()
    # The module is not initialized while it is precompiled.
    register_npu_dialect!()
    register_fused_kind!()
    register_nputile_dialect!()
    array(T, dims...) = NPUArray{T, length(dims)}(nothing, Array{T}(undef, dims...))
    lazy(f, args...) = Broadcast.broadcasted(f, args...)
    W, x, b = array(BFloat16, 16, 100), array(BFloat16, 100, 20), array(BFloat16, 16)
    plain = Statement(nothing, array(Float32, 16, 20), MatMul(W, x), Any[])
    logits = lazy(workload_bias, MatMul(W, x), b)
    fused, _, arguments = fuse(Broadcast.instantiate(lazy(BFloat16, lazy(workload_activation, logits))))
    h = array(BFloat16, 16, 20)
    layer = Statement(fused, h, MatMul(W, x), arguments)
    # Without a bias: the element type of an expression that is not yet computed
    # is Julia's for the scalars.
    fused, _, arguments = fuse(column_softmax(MatMul(W, x)).broadcast)
    head = Statement(fused, array(Float32, 16, 20), MatMul(W, x), arguments)
    # The launches of each, and of a run of two.
    foreach(statement -> planned_launches_of([statement]), (plain, layer, head))
    planned_launches_of([layer, Statement(nothing, array(Float32, 16, 20), MatMul(array(BFloat16, 16, 16), h), Any[])])
    # The check of the lock instructions, but for the run of `llc`.
    close_locks("core:\n\tnop\t\n\tjnz\tr2, #core\n\trel\t#50, r1\n\tnop\t\n\tacq\t#51, r0\n")
    precompile(close_locks_message, (String, String))
    precompile(Core.kwcall, (@NamedTuple{flags::Vector{String}}, typeof(close_locks_message), String, String))
    precompile(checked_compile, (String,))
    mode_faults("core:\n\tmov\tcrsrsmode, #1\n\tvsrs.4x\twh0, cml0, s1, srssign1\n", "call @llvm.aie2p.I256.v32.acc32.srs(")
    precompile(mode_faults_message, (String,))
    precompile_tile_kernels(array, lazy)
    # The pass over typed code (`fuse/program.jl`).
    fused_workload()
    forget_compiled!()
    # What was recorded is of the session that precompiled.
    forget_fused!()
    return nothing
end

# Networks of `@fuse` as tile kernels: their stages have the tiles of every kind
# of kernel of a product, over the rows and the columns of the array.
function precompile_tile_kernels(array, lazy)
    function layer(T, M, x, activation)
        product = MatMul(array(eltype(x), M, size(x, 1)), x)
        summed = lazy(workload_bias, product, array(eltype(x) === Int8 ? Int32 : BFloat16, M))
        fused, _, arguments = fuse(activation(summed))
        return Statement(fused, array(T, M, size(x, 2)), product, arguments)
    end
    hidden(sums) = Broadcast.instantiate(lazy(BFloat16, lazy(workload_activation, sums)))
    narrow(sums) = Broadcast.instantiate(lazy(shift_round_saturate, Int8, lazy(workload_activation, sums), 7))
    softmax(sums) = column_softmax(sums.args[1]).broadcast
    function network(sizes, x, activation, T, last)
        run = Statement[]
        for M in Base.front(sizes)
            push!(run, layer(eltype(x), M, isempty(run) ? x : run[end].dest, activation))
        end
        return push!(run, layer(T, Base.last(sizes), run[end].dest, last))
    end
    runs = (
        network((128, 10), array(BFloat16, 784, 256), hidden, BFloat16, hidden),
        network((512, 10), array(BFloat16, 512, 1024), hidden, Float32, softmax),
        network((256, 64), array(Int8, 784, 64), narrow, Int8, narrow),
    )
    for run in runs
        for launch in planned_launches_of(run)
            kernels = unique(kernel_identity, TileKernel[s.kernel for s in launch.tiles.stages])
            generate_mlir(canonical_program(kernels_design(kernels)))
        end
    end
    empty_plans!()
    forget_kernels!(; identities = true)
    return nothing
end

# What a process compiles between the list of stages of a fused function and
# its first launch on tile kernels: the launches of a layer and of three layers
# as the planner of products makes them, their tile kernels, the MLIR of the
# design of each launch, and the runtime sequence and the header of the launch.
# The placed design is `aiecc`'s, so the columns of the shim tiles are made up.
function tile_workload()
    array(T, dims...) = NPUArray{T, length(dims)}(nothing, Array{T}(undef, dims...))
    lazy(f, args...) = Broadcast.broadcasted(f, args...)
    function layer(T, W, x, b)
        logits = lazy(workload_bias, MatMul(W, x), b)
        bc = T === Float32 ? logits : lazy(T, lazy(workload_activation, logits))
        h = array(T, size(W, 1), size(x, 2))
        return (h, Broadcast.instantiate(bc)), h
    end
    x = array(BFloat16, 784, 64)
    first, h1 = layer(BFloat16, array(BFloat16, 512, 784), x, array(BFloat16, 512))
    second, h2 = layer(BFloat16, array(BFloat16, 512, 512), h1, array(BFloat16, 512))
    third, _ = layer(Float32, array(BFloat16, 10, 512), h2, array(BFloat16, 10))
    for stages in (StageList([first]), StageList([first, second, third]))
        # What a list of stages is planned by, up to the design of each launch.
        planned, _ = invokelatest(planned_launches, stages, stage_runs(stages))
        foreach(launch -> precompile(launch.own, ()), planned)
        statements = stage_statements(stages)
        arrays, launches = run_slots(statements)[1], planned_launches_of(statements)
        for launch in launches
            run = launch.tiles
            stages = run.stages
            given = NPUArray[a for a in arrays[launch.arrays]]
            kernels = unique(kernel_identity, TileKernel[s.kernel for s in stages])
            rows = over_rows(kernels) &&
                rows_pay(
                map(s -> s.grid, stages), map(s -> own_bytes(s.kernel, map(b -> size(given[b]), s.arrays)), stages),
                shared_weight(design_streams(kernels)),
            )
            design = TileDesign(core_plans(kernels); rows)
            program = canonical_program(design)
            generate_mlir(program)
            shims = Dict{String, Int}(f.name => (i - 1) % 8 for (i, f) in enumerate(fifos(program)))
            compiled = CompiledTileDesign(
                design, CompiledProgram(program, UInt8[], UInt32[]), shims,
                Dict{UInt, Int}(kernel_identity(k) => i for (i, k) in enumerate(kernels)), Dict{Any, Any}(), ReentrantLock(),
            )
            packed = NPUArray[array(BFloat16, 16, weight_columns(p.kernel)) for p in run.packed]
            all = NPUArray[given; packed]
            parts = launch_parts(compiled, stage_kinds(compiled, stages), stages, all; whole_stores = true)
            generate_sequence(parts.program)
            header_words(design, parts.stages)
        end
    end
    # What needs a device or `aiecc`, which the workloads do not run.
    precompile(scope_launches, (StageList,))
    precompile(stores_nothing, (StageList, Vector{NPUArray}))
    precompile(tile_plan, (TileRun, Vector{NPUArray}))
    # The kernels and plans are of the session that precompiled.
    forget_kernels!(; identities = true)
    # So is what the layers above recorded.
    forget_fused!()
    return nothing
end

# Julia keeps the code that a workload compiles for methods of other packages,
# such as Base's for IRON's types, only if a method of this package calls it
# with types that are known. Most of the code that plans and emits designs is
# reached by dispatch instead (see `@max_methods` in `IRON.jl`), so everything
# that is inferred while the workload runs is marked to be kept, as
# PrecompileTools does it.
if ccall(:jl_generating_output, Cint, ()) == 1
    ccall(:jl_tag_newly_inferred_enable, Cvoid, ())
    try
        precompile_workload()
        tile_workload()
    finally
        ccall(:jl_tag_newly_inferred_disable, Cvoid, ())
    end
end
