# What a process compiles before its first matrix product, run while the package
# is precompiled so that the compiled code is kept with it: the MLIR of a
# shape-generic design, which takes the kernel compiler through the program of a
# core, and the runtime sequence of a product on it. Nothing here uses a device
# or `aiecc`.
function precompile_workload()
    array(T, dims...) = NPUArray{T, 2}(nothing, Matrix{T}(undef, dims...))
    ops = [MatMulOp(nothing, array(Float32, 16, 20), array(BFloat16, 16, 100), array(BFloat16, 100, 20), Any[])]
    layout, _ = generic_layout(ops)
    cols = generic_cols(layout.stages)
    generate_mlir(generic_program(layout; cols, header = 4, canonical = true))
    generate_sequence(generic_program(layout; cols, header = 4))
    return nothing
end

ccall(:jl_generating_output, Cint, ()) == 1 && precompile_workload()
