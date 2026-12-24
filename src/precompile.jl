# What a process compiles before its first launch, run while the package is
# precompiled so that the compiled code is kept with it: the MLIR of the designs
# of a plain product, of a layer with a fused function and of a softmax, which
# take the recording of expressions and the kernel compiler through the programs
# of their cores, and their runtime sequences, and the designs of networks of
# tile kernels. Nothing here uses a device or `aiecc`.

# What a layer's activation is to the cores: NNlib's `relu` of a `Vec`.
workload_activation(x) = max(x, zero(x))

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
    function design(statements)
        layout, _ = generic_layout(launch_stages(statements))
        cols = generic_cols(layout.stages)
        header = buffers(layout) + 1
        generate_mlir(generic_program(layout; cols, header, canonical = true))
        return generate_sequence(generic_program(layout; cols, header))
    end
    W, x, b = array(BFloat16, 16, 100), array(BFloat16, 100, 20), array(BFloat16, 16)
    plain = Statement(nothing, array(Float32, 16, 20), MatMul(W, x), Any[])
    design([plain])
    logits = lazy(workload_bias, MatMul(W, x), b)
    fused, _, arguments = fuse(Broadcast.instantiate(lazy(BFloat16, lazy(workload_activation, logits))))
    h = array(BFloat16, 16, 20)
    layer = Statement(fused, h, MatMul(W, x), arguments)
    # Without a bias: the element type of an expression that is not yet computed
    # is Julia's for the scalars.
    fused, _, arguments = fuse(column_softmax(MatMul(W, x)).broadcast)
    head = Statement(fused, array(Float32, 16, 20), MatMul(W, x), arguments)
    design([layer])
    design([head])
    # The launches of each, and of a run of two.
    foreach(statement -> schedule([statement]), (plain, layer, head))
    schedule([layer, Statement(nothing, array(Float32, 16, 20), MatMul(array(BFloat16, 16, 16), h), Any[])])
    empty!(SCHEDULES)
    # The check of the lock instructions, but for the run of `llc`.
    close_locks("core:\n\tnop\t\n\tjnz\tr2, #core\n\trel\t#50, r1\n\tnop\t\n\tacq\t#51, r0\n")
    precompile(close_locks_message, (String, String))
    precompile(Core.kwcall, (@NamedTuple{flags::Vector{String}}, typeof(close_locks_message), String, String))
    precompile(checked_compile, (String,))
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
    Base.ScopedValues.with(ON_TILES => true) do
        for run in runs
            for launch in last(schedule(run))
                launch.tiles === nothing && continue
                kernels = unique(kernel_identity, TileKernel[s.kernel for s in launch.tiles.stages])
                generate_mlir(canonical_program(kernels_design(kernels)))
            end
        end
    end
    empty_plans!()
    foreach(empty!, (FUSED_KERNELS, TILE_KERNELS, INTERNED_KERNELS, KERNELS_BY_ID, CORE_PLANS, KERNELS_FIT, PLANNED_DESIGNS))
    return nothing
end

ccall(:jl_generating_output, Cint, ()) == 1 && precompile_workload()
