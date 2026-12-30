# Executing a kernel, to check what it computes rather than what it looks like.
#
# The kernel is lowered to LLVM and JIT-compiled for the host. That is not the NPU,
# but it is the same scf/arith/memref the core is built from (except for the
# scalar float operations a core computes through compiler-rt calls), so running it
# here validates the Julia -> MLIR translation on its own, without a device or the
# MLIR-AIE toolchain. A kernel that reads correctly and computes wrong -- an
# off-by-one in a subscript, a mixed-up loop-carried value -- fails here.

using IRON: Tile, compile_kernel!, context, memref_type, region
using MLIR: IR, API
using MLIR.Dialects: func

# The struct MLIR passes for a memref behind `llvm.emit_c_interface`: the pointers,
# the offset, then the sizes and strides. NTuple fields are laid out inline, so this
# matches the C struct.
struct MemRefDescriptor{T, N}
    allocated::Ptr{T}
    aligned::Ptr{T}
    offset::Int64
    sizes::NTuple{N, Int64}
    strides::NTuple{N, Int64}
end

# A `Tile` is column-major and lowers to a memref of the reversed, row-major shape
# (see `memref_type`), which is byte-for-byte a Julia array's own column-major
# storage. So the buffer is passed straight through -- no transpose -- and described
# with the reversed shape and its row-major strides.
function descriptor(storage::Array{T, N}, dims::NTuple{N, Int}) where {T, N}
    rdims = reverse(dims)
    strides = ntuple(i -> prod(rdims[(i + 1):end]; init = 1), N)
    ptr = pointer(storage)
    return MemRefDescriptor{T, N}(ptr, ptr, 0, Int64.(rdims), Int64.(strides))
end

# `mod` with the `Int8` factors of its products as `Int32`, the type of the sums. The vector
# unit of a core multiplies the two types, which the passes for the host do not.
function widened_products(mod::IR.Module, ctx::IR.Context)
    text = string(mod)
    occursin(r"vector\.contract.* : vector<\w+xi8>", text) || return mod
    count = 0
    product = r"^(.* = vector\.contract .*\} )(%\w+), (%\w+), (%\w+) : vector<(\w+)xi8>, vector<(\w+)xi8> into (vector<\w+xi32>)"m
    wide = replace(
        text, product => function (line)
            start, a, b, sums, A, B, C = match(product, line)
            count += 1
            return """%wide_a$count = arith.extsi $a : vector<$(A)xi8> to vector<$(A)xi32>
            %wide_b$count = arith.extsi $b : vector<$(B)xi8> to vector<$(B)xi32>
            $start%wide_a$count, %wide_b$count, $sums : vector<$(A)xi32>, vector<$(B)xi32> into $C"""
        end
    )
    return parse(IR.Module, wide; context = ctx)
end

"""
    jit_kernel(f, argtypes; core = false, pointers = false, change! = Returns(nothing)) -> (engine, fptr)

Compile `f` for the host. The C wrapper takes one `MemRefDescriptor` pointer
per argument. Keep `engine` alive while calling `fptr`.

With `core`, the kernel has the operations that it has in a core of a design, and
the routines that these call to round to narrow floats are those of Julia's runtime.
With `pointers`, that code has loops that carry pointers, as on a core.
`change!(ctx, block)` can change the kernel's operations before they are compiled.
"""
function jit_kernel(@nospecialize(f), @nospecialize(argtypes); pointers::Bool = false, core::Bool = pointers, change! = Returns(nothing))
    API.mlirRegisterAllPasses()
    ctx = context()
    API.mlirRegisterAllLLVMTranslations(ctx)
    loc = IR.Location(; context = ctx)

    types = IR.Type[memref_type(ctx, T) for T in argtypes.parameters]
    block = IR.Block(types, [loc for _ in types])
    args = IR.Value[IR.argument(block, i) for i in eachindex(types)]
    design = IRON.DesignContext()
    context_of_core = core ? IRON.CoreContext(design) : nothing
    compile_kernel!(ctx, block, f, argtypes, args; core = context_of_core)
    pointers && IRON.carry_pointers!(ctx, context_of_core, block)
    change!(ctx, block)
    push!(block, func.return_(IR.Value[]; location = loc))

    fn = func.func_(;
        sym_name = IR.Attribute("kernel"; context = ctx),
        function_type = IR.FunctionType(types, IR.Type[]; context = ctx),
        body = region(block),
        location = loc,
    )
    # Discardable, not inherent: `llvm.emit_c_interface` belongs to the llvm dialect
    # rather than to func.func, and asks for the wrapper this test calls.
    IR.setattr!(fn, "llvm.emit_c_interface", IR.Attribute(API.mlirUnitAttrGet(ctx)))

    mod = IR.Module(loc)
    push!(IR.body(mod), fn)
    if core
        names = ("__truncsfbf2" => "julia__truncsfbf2", "__truncsfhf2" => "julia__gnu_f2h_ieee")
        text = replace(string(IR.Operation(mod)), "\"$(IRON.EXTERNAL_CALL)\"" => "\"func.call\"", names...)
        declared = join("func.func private @$(replace(name, names...))$type\n" for (name, type) in design.externals)
        mod = parse(IR.Module, replace(text, "module {" => "module {\n" * declared; count = 1); context = ctx)
    end

    # An invalid kernel is an error here, where the passes would crash on it.
    IR.verify(IR.Operation(mod)) || error("IRON: the kernel's MLIR is invalid (see the diagnostics above)")

    mod = widened_products(mod, ctx)

    # Run the passes on the top-level module. A nested `builtin.module`
    # pipeline would only visit submodules. Convert branches after their
    # producers so `index` arguments from `scf.if` already have LLVM types.
    pm = IR.PassManager(; context = ctx)
    IR.add_pipeline!(
        IR.OpPassManager(pm),
        "convert-scf-to-cf,convert-vector-to-llvm," *
            "convert-math-to-llvm,convert-arith-to-llvm,finalize-memref-to-llvm,convert-func-to-llvm," *
            "convert-cf-to-llvm,reconcile-unrealized-casts",
    )
    IR.run!(pm, mod)

    engine = IR.ExecutionEngine(mod, 2)
    fptr = IR.lookup(engine, "_mlir_ciface_kernel")
    fptr === nothing && error("IRON: could not find the compiled kernel")
    return engine, fptr
end

# The bytes that the address of a tile is a multiple of: those of the longest vector, so that
# loads through a `Cursor` are aligned as on a core.
const TILE_ALIGNMENT = 256

# A copy of `A` at such an address, and the memory that it is in, which has to be kept.
function aligned_copy(A::AbstractArray{T}) where {T}
    memory = Vector{UInt8}(undef, sizeof(T) * length(A) + TILE_ALIGNMENT)
    start = pointer(memory) + mod(-Int(pointer(memory)), TILE_ALIGNMENT)
    copied = unsafe_wrap(Array, Ptr{T}(start), size(A))
    return copyto!(copied, A), memory
end

"""
    run_kernel(f, argtypes, arrays...; keywords...) -> nothing

Compile and run `f` on the host over `arrays`, which are ordinary Julia arrays in
logical layout. Outputs are updated in place. The keywords are those of `jit_kernel`.
"""
function run_kernel(@nospecialize(f), @nospecialize(argtypes), arrays::AbstractArray...; keywords...)
    engine, fptr = jit_kernel(f, argtypes; keywords...)
    copies = map(aligned_copy, arrays)
    storage = map(first, copies)
    descriptors = [
        Ref(descriptor(s, size(A))) for (s, A) in zip(storage, arrays)
    ]

    GC.@preserve engine copies descriptors begin
        ptrs = [Base.unsafe_convert(Ptr{Cvoid}, d) for d in descriptors]
        if length(ptrs) == 2
            @ccall $fptr(ptrs[1]::Ptr{Cvoid}, ptrs[2]::Ptr{Cvoid})::Cvoid
        elseif length(ptrs) == 3
            @ccall $fptr(
                ptrs[1]::Ptr{Cvoid}, ptrs[2]::Ptr{Cvoid}, ptrs[3]::Ptr{Cvoid}
            )::Cvoid
        else
            error("IRON: jit test supports 2 or 3 arguments, got $(length(ptrs))")
        end
    end

    for (A, s) in zip(arrays, storage)
        copyto!(A, s)
    end
    return nothing
end
