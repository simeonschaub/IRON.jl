```@meta
CurrentModule = IRON
```

# Looking at what is compiled

An `@fuse` expression goes through several steps before it runs on the NPU,
and each of them has a form that can be printed. The tools on this page print
them. They follow the tools of Julia and of its GPU packages: where
`@code_llvm f(x)` shows the LLVM IR of a call on the host and CUDA.jl's
`@device_code_llvm` that of the kernels a GPU expression compiles,
`@device_code_llvm` here shows that of the cores of every design that the
expression launches.

| Macro | Function | Shows |
|---|---|---|
| [`@device_code_plan`](@ref) | [`IRON.code_plan`](@ref) | the launches, their designs and layouts, and what came from which cache |
| [`@device_code_npu`](@ref) | [`IRON.code_npu`](@ref) | the IR of the statements (`npu` dialect), after a pass of your choice |
| [`@device_code_lowered`](@ref) | [`IRON.code_lowered`](@ref) | the kernels of the cores, as lowered Julia code |
| [`@device_code_typed`](@ref) | [`IRON.code_typed`](@ref) | the kernels after inference and optimization |
| [`@device_code_warntype`](@ref) | [`IRON.code_warntype`](@ref) | the same with the types that are not concrete marked |
| [`@device_code_structured`](@ref) | [`IRON.code_structured`](@ref) | the kernels with loops and branches as regions, and the code of the fused functions |
| [`@device_code_mlir`](@ref) | [`IRON.code_mlir`](@ref) | the MLIR of the design that `aiecc` is given |
| [`@device_code_sequence`](@ref) | [`IRON.code_sequence`](@ref) | the runtime sequence: what the host transfers |
| [`@device_code_insts`](@ref) | [`IRON.code_insts`](@ref) | the NPU instructions, decoded |
| [`@device_code_llvm`](@ref) | [`IRON.code_llvm`](@ref) | the LLVM IR of the cores |
| [`@device_code_native`](@ref) | [`IRON.code_native`](@ref) | their assembly |
| [`@device_code`](@ref) | [`IRON.device_code`](@ref) | nothing: returns everything, or writes it to a directory |

The macros are exported. The functions are public and are called with the
module's name.

## An expression

The examples use one layer of a network:

```julia
using IRON, NNlib
using BFloat16s: BFloat16

W, b = NPUArray(BFloat16.(randn(Float32, 512, 784) ./ 28)), NPUArray(zeros(BFloat16, 512))
x = NPUArray(rand(BFloat16, 784, 1024))
h = NPUArray{BFloat16}(undef, 512, 1024)

layer!(h, W, x, b) = @fuse h .= BFloat16.(relu.(W * x .+ b))
```

A macro runs its expression as usual and prints what it asked for of
everything that the expression launched:

```julia-repl
julia> @device_code_plan layer!(h, W, x, b)
IRON.DeviceCode: 1 run of statements in 1 launch
run 1: 1 statement in 1 launch; shape-generic designs on; schedule: made now
  launch 1: 1 matrix product
    statements 1:1; plan: made now
    design: shape-generic, on 8 columns of cores; from the on-disk cache
    instructions: 3180 words; from the on-disk cache
    tiles: A 64 × 64 BFloat16, B 64 × 64 BFloat16, result 64 × 64; 4 rows of cores
    buffers: 5, the last one the headers
    product 1: 512 × 784 BFloat16 by 784 × 1024 BFloat16, stored as BFloat16, Epilogue(BFloat16(relu(+(x, a1))))
      1 band on 8 columns of cores, 64 rows of a tile
      its arrays are used where they are
```

This is the place to see why a call was slow or fast. The schedule, the plan,
the design and the instructions each say where they came from: made or built
now, from the on-disk cache, or kept by the session. The second call has
everything:

```julia-repl
julia> @device_code_plan layer!(h, W, x, b)
IRON.DeviceCode: 1 run of statements in 1 launch
run 1: 1 statement in 1 launch; shape-generic designs on; schedule: of this session
  launch 1: 1 matrix product
    statements 1:1; plan: the launch had it
    design: shape-generic, on 8 columns of cores; of this session
    instructions: 3180 words; of this session
    ...
```

The tools show a launch whether or not anything was compiled for it. Julia's
GPU packages show only what an expression compiles, so their macros print
nothing for a call that is already compiled; here the second call prints the
same MLIR as the first.

### Arguments of the macros

Every macro takes, before the expression and in any order:

- an `io` to print to instead of `stdout`;
- `launch = false`, to compile and not run (see below);
- the keywords of its function: `@device_code_npu pass = :fuse ex`,
  `@device_code_llvm optimize = false ex`.

```julia
open("layer.mlir", "w") do io
    @device_code_mlir io core = 1 layer!(h, W, x, b)
end
```

The expression is evaluated in a scope of its own, as in the GPU packages: a
variable that it assigns is not defined afterwards. Assign inside a `Ref`, or
call the function form.

If the expression throws, the macros print what it launched up to there and
rethrow. If it launches and compiles nothing, they throw an error that says so.

### Without launching

With `launch = false` the expression is taken through scheduling and no
further: nothing is launched and the device is not opened, so this works on a
machine without an NPU. The arrays keep their contents. Reading a destination
of the expression inside of it is an error, since nothing computed it. Arrays
that the expression allocates have no device buffer.

```julia-repl
julia> @device_code_plan launch = false layer!(h, W, x, b)
IRON.DeviceCode: 1 run of statements in 1 launch (compiled only: nothing was launched)
run 1: 1 statement in 1 launch; shape-generic designs on; schedule: of this session
  launch 1: 1 matrix product
    statements 1:1; plan: none: nothing was launched
    design: shape-generic, on 8 columns of cores; of this session
    ...
```

The tools then build what they show from the statements: up to the MLIR that
needs no toolchain, and the later ones run `aiecc` when they are asked.

## The steps

### The IR of the statements

[`@device_code_npu`](@ref) prints the statements of a run in the `npu` dialect
([The `npu` dialect](@ref) is its reference). `pass` chooses the stage:
`:record` is what the statements say, `:fuse` has each product with what is
fused into it, and `:partition`, the default, has the launches.

```julia-repl
julia> @device_code_npu pass = :record layer!(h, W, x, b)
# run 1: 1 statement in 1 launch, after `record`
IR ^1(%1::Nothing, %2::IRON.Arr{BFloat16, 2}, %3::IRON.Arr{BFloat16, 2}, %4::IRON.Arr{BFloat16, 1}, %5::IRON.Arr{BFloat16, 2}) {
  %6 = npu.matmul %2, %3 {size = (512, 784, 1024)} :: IRON.Arr{Float32, 2}
  %7 = npu.argument %4 {index = 2} :: IRON.Arr{BFloat16, 1}
  #3: %8 = npu.map %6, %7 {bcast = (:elem, :row)} :: IRON.Arr{BFloat16, 2} {
    ^2(%9::Vec{16, Float32}, %10::Vec{16, BFloat16}):
      %11 = julia.call +, %9, %10 :: Vec{16, Float32}
      %12 = julia.call NNlib.relu, %11 :: Vec{16, Float32}
      %13 = julia.call IRON.convert_elements, BFloat16, %12 :: Vec{16, BFloat16}
      core.yield %13
  }
  %14 = npu.store %8, %5 :: IRON.Arr{BFloat16, 2}
  core.return nothing
}
```

After `:partition` the same operations are inside an `npu.stage`, and the
stages that run together inside an `npu.launch`. Two statements that you
expected in one launch and that show up in two are seen here.

### The kernels

Each core runs a Julia function, the kernel of its worker.
[`@device_code_lowered`](@ref), [`@device_code_typed`](@ref) and
[`@device_code_warntype`](@ref) print it as their namesakes in
InteractiveUtils do, once for each distinct kernel of a design, with the
workers that run it:

```julia-repl
julia> @device_code_typed layer!(h, W, x, b)
# run 1, launch 1: 1 matrix product
# kernel staged_core(::IRON.FifoHandle{1, IRON.Consume, Tile{BFloat16, Tuple{64, 64, 1}}}, ..., ::Tuple{IRON.GenericStage{64, IRON.Hole{0x271755ae825badd0}, BFloat16}}), of workers 1:32
CodeInfo(
1 ─── %1   =    invoke IRON.acquire!(a::IRON.FifoHandle{1, IRON.Consume, Tile{BFloat16, Tuple{64, 64, 1}}})::Tile{BFloat16, Tuple{64, 64, 1}}
│     %2   =    invoke Base.getindex(%1::Tile{BFloat16, Tuple{64, 64, 1}}, 1::Int64, 1::Int64, 1::Int64)::BFloat16
│     %3   = intrinsic Base.bitcast(UInt16, %2)::UInt16
...
```

The typed code is inferred the way the kernel compiler infers it, which is not
quite the host's: the compiler keeps calls of the vector operations as calls.
They take `optimize` and `debuginfo` like the functions of InteractiveUtils.

The kernel of an `@fuse` launch is a template of this package. Your function
(`relu.(... .+ b)` here) is not in its Julia code: a `Hole` stands for it, and
the kernel compiler puts the code in where the template calls it.
[`@device_code_structured`](@ref) shows both, the kernel in the structured
form that the compiler emits MLIR from and, after it, the code of each
function as it was put in:

```julia-repl
julia> @device_code_structured layer!(h, W, x, b)
# run 1, launch 1: 1 matrix product
# kernel staged_core(...), of workers 1:32
IR ^1(%1::typeof(IRON.staged_core), %2::IRON.FifoHandle{1, IRON.Consume, Tile{BFloat16, Tuple{64, 64, 1}}}, ...) {
  %229 = julia.invoke IRON.acquire!, %2 {...} :: Tile{BFloat16, Tuple{64, 64, 1}}
  ...
}
# spliced for store_column!(::IRON.Hole{0x271755ae825badd0}, ::Tile{Float32, Tuple{64, 64, 1}}, ::Tile{BFloat16, Tuple{64, 64, 1}}, ::Tile{BFloat16, Tuple{64, 1, 1}}, ::Val{64}, ::Type{BFloat16}, ::Int64): Epilogue(BFloat16(relu(+(x, a1))))
IR ^1(%1::Nothing, %2::Tile{Float32, Tuple{64, 64, 1}}, %3::Tile{BFloat16, Tuple{64, 64, 1}}, %4::Tile{BFloat16, Tuple{64, 1, 1}}, %5::Int64) {
  %6 = julia.call IRON.vload, Vec{16, Float32}, %2, 1, %5, 1 :: Vec{16, Float32}
  %7 = julia.call IRON.vload, Vec{16, BFloat16}, %4, 1, 1, 1 :: Vec{16, BFloat16}
  %8 = julia.invoke IRON.vcast, Vec{16, Float32}, %6 {...} :: Vec{16, Float32}
  %9 = julia.invoke IRON.vcast, Vec{16, Float32}, %7 {...} :: Vec{16, Float32}
  %10 = julia.invoke IRON.vadd, %8, %9 {...} :: Vec{16, Float32}
  ...
```

### The design

[`@device_code_mlir`](@ref) prints the module that `aiecc` compiles: the tiles,
the FIFOs, the code of every core and the runtime sequence. For the 32 cores
of this design that is 17,000 lines, so `core = i` prints one core only:

```julia-repl
julia> @device_code_mlir core = 1 layer!(h, W, x, b)
// run 1, launch 1: 1 matrix product
    %74 = "aie.core"(%0) <{stack_size = 4096 : i32}> ({
      %cst = arith.constant dense<0> : vector<16xi32>
      %cst_0 = arith.constant dense<0.000000e+00> : vector<16xf32>
      %c2_i32 = arith.constant 2 : i32
      ...
```

`canonicalize = false` prints the module as the kernel compiler emitted it,
before MLIR's canonicalization.

[`@device_code_sequence`](@ref) prints the runtime sequence for the sizes of
the launch, which says what the host sends to and takes from which FIFO.
A shape-generic design is compiled once with a fixed sequence, and each size
gets its own; this is the one that ran:

```julia-repl
julia> @device_code_sequence layer!(h, W, x, b)
// run 1, launch 1: 1 matrix product
"aie.runtime_sequence"() <{sym_name = "sequence"}> ({
^bb0(%arg0: memref<784x512xbf16>, %arg1: memref<1024x784xbf16>, %arg2: memref<1024x512xbf16>, %arg3: memref<64x512xbf16>, %arg4: memref<512x64xbf16>):
  %0 = "aiex.dma_configure_task_for"() <{alloc = @c_out1, issue_token = true}> ({
    "aie.dma_bd"(%arg2) <{..., static_len = 49152 : i32, static_offset = 0 : i32, static_sizes = array<i64: 1, 1, 768, 64>, static_strides = array<i64: 0, 0, 512, 1>}> : (memref<1024x512xbf16>) -> ()
    ...
```

### The instructions

`aiecc` turns the runtime sequence into the instructions that the NPU's
firmware runs: writes of registers, mostly of the buffer descriptors of the
shim DMAs. [`@device_code_insts`](@ref) decodes them:

```julia-repl
julia> @device_code_insts layer!(h, W, x, b)
# run 1, launch 1: 1 matrix product
# 3180 words: 328 operations for a device of 8 columns and 6 rows (format 0.1)
blockwrite    tile(0, 0) + 0x1d000 = [0x00006000, 0x00000000, 0x00000000, 0x02000000, 0xf00000ff, 0x02000000, 0x00000000, 0x0e000000]
address_patch tile(0, 0) + 0x1d004 += address of host buffer 3
blockwrite    tile(0, 0) + 0x1d020 = [0x00002000, 0x000c0000, 0x00000000, 0x02000000, 0xd00000ff, 0x02000000, 0x00000000, 0x02000000]
address_patch tile(0, 0) + 0x1d024 += address of host buffer 3 + 786432 bytes
maskwrite32   tile(0, 0) + 0x1d200 = 0x00000f00 & 0x00001f00
write32       tile(0, 0) + 0x1d204 = 0x80000000
...
```

`tile(column, row)` is the tile whose register is written, and the number
after it the register's offset. `address_patch` adds the address of one of the
launch's buffers, counted from 1 in the order of the runtime sequence's
arguments; `sync` waits for a transfer to end. `raw = true` prints the words
in hexadecimal instead.

### LLVM IR and assembly

`aiecc` lowers the code of each core to LLVM IR and compiles it with the AIE
fork of LLVM. Neither form is kept by a normal build, so
[`@device_code_llvm`](@ref) and [`@device_code_native`](@ref) build the design
once more, outside the cache, with `aiecc` told to keep its intermediate
files. That takes as long as a first build: a few seconds for a small design,
20 to 30 seconds for the 32 cores of a product. A second tool on the same
[`IRON.DeviceCode`](@ref) uses the same build.

Cores with the same code are compiled once and printed once, with the cores
they are for:

```julia-repl
julia> @device_code_llvm layer!(h, W, x, b)
; run 1, launch 1: 1 matrix product
; core program canonical_D634BA88893811A8, of 32 cores: main_core_0_2, main_core_0_3, ..., main_core_7_5
target datalayout = "e-m:e-p:20:32-i1:8:32-i8:8:32-i16:16:32-i32:32:32-f32:32:32-i64:32-f64:32-a:0:32-n32"
target triple = "aie2p"

@__aiecc_canon_0 = external local_unnamed_addr global [1 x [1 x [64 x bfloat]]]
@__aiecc_canon_1 = external local_unnamed_addr global [1 x [64 x [64 x float]]]
...
define void @__aiecc_canon_7() local_unnamed_addr #2 {
  tail call void @llvm.aie2p.set.ctrl.reg(i32 9, i32 1)
  tail call void @llvm.aie2p.set.ctrl.reg(i32 1, i32 12)
  br label %.outer
...
```

`optimize = false` prints the IR before LLVM's optimizations, `raw = true`
keeps the module header and the metadata, and `dir = path` leaves the build
directory of `aiecc` at `path`. The output is highlighted when `io` has color.

```julia-repl
julia> @device_code_native layer!(h, W, x, b)
; run 1, launch 1: 1 matrix product
; core program canonical_D634BA88893811A8, of 32 cores: main_core_0_2, main_core_0_3, ..., main_core_7_5
	.file	"LLVMDialectModule"
	.section	.text.__aiecc_canon_7,"ax",@progbits
	.globl	__aiecc_canon_7                 // -- Begin function __aiecc_canon_7
	.p2align	4
	.type	__aiecc_canon_7,@function
__aiecc_canon_7:                        // @__aiecc_canon_7
.Lfunc_begin0:
// %bb.0:
	nopa	;		nopb	;		paddxm	 [sp], #640;		nops	
	st	 r12, [sp, #-84]                // 4-byte Folded Spill
	...
```

The assembly is what the compiler emits for the object file of the core
(`llc` with the arguments of the build), not a disassembly of the linked
program.

## Everything at once

[`@device_code`](@ref) prints nothing and returns an [`IRON.DeviceCode`](@ref),
which every function above takes. That is the way to look at several steps of
one run without running it several times:

```julia-repl
julia> code = @device_code layer!(h, W, x, b);

julia> code
IRON.DeviceCode: 1 run of statements in 1 launch
run 1: 1 statement in 1 launch; shape-generic designs on; schedule: of this session
...

julia> IRON.code_npu(code; pass = :fuse)

julia> IRON.code_mlir(code[1]; core = 32)
```

Indexing and iterating give the designs, one [`IRON.DesignCode`](@ref) for
each launch and for each hand-written design that was compiled or run. The
functions take one of them too, and an `io` as their first argument.

With `dir`, everything is written to files, as CUDA.jl's `@device_code dir =
...` does:

```julia-repl
julia> @device_code dir = "layer-code" layer!(h, W, x, b);

shell> ls layer-code layer-code/run1-launch1
layer-code:
plan.txt  run1-launch1  run1.fuse.npu  run1.partition.npu  run1.record.npu

layer-code/run1-launch1:
aiecc  design.mlir  design.xclbin  insts.bin  insts.txt  lowered.jl  native.asm  opt.ll  sequence.mlir  structured.rir  typed.jl  unopt.ll  warntype.txt
```

`aiecc` is the build directory, with the log of the build and every file
`aiecc` leaves on the way, among them the placed and routed design and the
linked programs of the cores.

## Designs written by hand

The same tools take a design of the low-level API. A [`Program`](@ref) can be
given to the functions as it is:

```julia
const Buf = Tile{Int32, Tuple{1024}}

function add_one(a::Buf, b::Buf)
    for i in 1:1024
        b[i] = a[i] + Int32(1)
    end
    return nothing
end

of_in, of_out = ObjectFifo{Buf}("in"), ObjectFifo{Buf}("out")
rt = Runtime()
start!(rt, Worker(add_one, [consumer(of_in), producer(of_out)]))
fill!(rt, producer(of_in), 1)
drain!(rt, consumer(of_out), 2)
program = Program(npu2, rt, [Buf, Buf])
```

```julia-repl
julia> IRON.code_insts(program)
# 75 words: 8 operations for a device of 8 columns and 6 rows (format 0.1)
blockwrite    tile(0, 0) + 0x1d000 = [0x00000400, 0x00000000, 0x00000000, 0x00000000, 0xc0000000, 0x02000000, 0x00000000, 0x02000000]
address_patch tile(0, 0) + 0x1d004 += address of host buffer 1
write32       tile(0, 0) + 0x1d214 = 0x00000000
blockwrite    tile(0, 0) + 0x1d020 = [0x00000400, 0x00000000, 0x00000000, 0x00000000, 0xc0000000, 0x02000000, 0x00000000, 0x02000000]
address_patch tile(0, 0) + 0x1d024 += address of host buffer 2
maskwrite32   tile(0, 0) + 0x1d200 = 0x00000f00 & 0x00001f00
write32       tile(0, 0) + 0x1d204 = 0x80000001
sync          tile(0, 0) channel 0 to the host
```

The macros collect every design that their expression compiles
([`IRON.compile`](@ref compile)) or runs ([`IRON.run!`](@ref run!)):

```julia-repl
julia> compiled = IRON.compile(program);

julia> a, o = NPUArray(Int32.(1:1024)), NPUArray{Int32}(undef, 1024);

julia> @device_code_plan IRON.run!(compiled, a, o)
IRON.DeviceCode: 0 runs of statements in 0 launches, 1 other design
design "main"
  1 worker (1 kernel), 2 FIFOs, 2 host buffers
  design: of this session
  instructions: 75 words
```

## One kernel

While writing a kernel it helps to see what the kernel compiler makes of the
function alone, before there is a design around it. The functions for the
kernels take a function and its argument types, like those of InteractiveUtils,
and need neither the toolchain nor an NPU:

```julia-repl
julia> IRON.code_structured(add_one, (Buf, Buf))
IR ^1(%1::typeof(add_one), %2::Tile{Int32, Tuple{1024}}, %3::Tile{Int32, Tuple{1024}}) {
  #25: scf.for 1, 1025, 1 {inclusive = false} {
    ^14(%4::Int64):
      %10 = julia.invoke Base.getindex, %2, %4 {target = CodeInstance for MethodInstance for getindex(::Tile{Int32, Tuple{1024}}, ::Int64)} :: Int32
      %11 = julia.call Base.add_int, %10, 1 :: Int32
      %12 = julia.invoke Base.setindex!, %3, %11, %4 {target = CodeInstance for MethodInstance for setindex!(::Tile{Int32, Tuple{1024}}, ::Int32, ::Int64)} :: Any
      core.yield
  }
  core.return Main.nothing
}

julia> IRON.code_mlir(add_one, (Buf, Buf))
module {
  func.func @add_one(%arg0: memref<1024xi32>, %arg1: memref<1024xi32>) {
    %c1_i32 = arith.constant 1 : i32
    %c1 = arith.constant 1 : index
    %c1025 = arith.constant 1025 : index
    scf.for %arg2 = %c1 to %c1025 step %c1 {
      %0 = arith.subi %arg2, %c1 : index
      %1 = memref.load %arg0[%0] : memref<1024xi32>
      %2 = arith.addi %1, %c1_i32 : i32
      memref.store %2, %arg1[%0] : memref<1024xi32>
    }
    return
  }
}
```

`IRON.code_lowered`, `IRON.code_typed` and `IRON.code_warntype` take the same
arguments. A function that a core cannot run fails here with the error that
compiling its design would give.

## What the tools cost

A program that uses none of them pays one read of a scoped value on each run
of statements and each launch of a hand-written design. Inside a macro, each
launch is noted with what it ran; the forms are only made when a function
prints them.
