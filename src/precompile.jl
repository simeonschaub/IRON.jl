# What a process compiles before its first launch, run while the package is
# precompiled so that the compiled code is kept with it: the MLIR of the designs
# of a plain product, of a layer with a fused function and of a softmax, which
# take the recording of expressions and the kernel compiler through the programs
# of their cores, and their runtime sequences. Nothing here uses a device or
# `aiecc`.

# What a layer's activation is to the cores: NNlib's `relu` of a `Vec`.
workload_activation(x) = max(x, zero(x))

# The sum of an element and its bias as the cores compute it. Written out,
# because `Float32 + BFloat16` is defined by BFloat16s, which this package does
# not load.
workload_bias(x::Vec{N, Float32}, b::Vec{N, BFloat16}) where {N} = x + Vec{N, Float32}(b)

function precompile_workload()
    # The module is not initialized while it is precompiled.
    register_npu_dialect!()
    array(T, dims...) = NPUArray{T, length(dims)}(nothing, Array{T}(undef, dims...))
    lazy(f, args...) = Broadcast.broadcasted(f, args...)
    function design(ops)
        layout, _ = generic_layout(ops)
        cols = generic_cols(layout.stages)
        header = buffers(layout) + 1
        generate_mlir(generic_program(layout; cols, header, canonical = true))
        return generate_sequence(generic_program(layout; cols, header))
    end
    W, x, b = array(BFloat16, 16, 100), array(BFloat16, 100, 20), array(BFloat16, 16)
    design([MatMulOp(nothing, array(Float32, 16, 20), W, x, Any[])])
    logits = lazy(workload_bias, MatMul(W, x), b)
    fused, _, arguments = fuse(Broadcast.instantiate(lazy(BFloat16, lazy(workload_activation, logits))))
    layer = MatMulOp(fused, array(BFloat16, 16, 20), W, x, arguments)
    # Without a bias: the element type of an expression that is not yet computed
    # is Julia's for the scalars.
    fused, _, arguments = fuse(column_softmax(MatMul(W, x)).broadcast)
    head = MatMulOp(fused, array(Float32, 16, 20), W, x, arguments)
    design([layer])
    design([head])
    @lock MATMUL_PLANS_LOCK launch_key([layer, head])
    # What was recorded is of the session that precompiled.
    forget_fused!()
    return nothing
end

ccall(:jl_generating_output, Cint, ()) == 1 && precompile_workload()
