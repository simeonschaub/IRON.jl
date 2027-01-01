```@meta
CurrentModule = IRON
```

# From Julia to the NPU

This page follows one small tile kernel through every level of the compiler:
Julia source, structured IR, the tiles report, MLIR, LLVM IR and assembly.
You do not need any of this to write kernels. It helps when you want to know
why a kernel is slow, or what an error message refers to.

All listings are abridged, and elisions are marked. File paths are
shortened. The details change between versions of IRON and of the toolchain,
and the code of the multiply loop in particular is being worked on, so read
the listings for their structure and print your own for the details.

```text
Julia function
   |  type inference, RegionIR            @device_code_structured
   v
structured IR with nputile operations
   |  index analysis, plan of a core      @device_code_tiles
   v
MLIR: 32 cores, FIFOs, transfers          @device_code_design, @device_code_sequence
   |  aiecc
   v
LLVM IR of each core
   |  llc for the AIE2P core
   v
machine code of each core, and a configuration of the array
```

## The kernel

A dense layer on `Int8`, without a bias: `y = W * x`, summed in `Int32`. A
grid point computes a strip of 8 columns of `y`, 32 rows at a time.

```julia
using IRON
import IRON.NPUTile as nt

function dense!(y, W, x, tiles)
    tm, tn, K = tiles
    j = nt.bid(1)                                  # this grid point: a block of tn columns
    xs = nt.load(x, (1, j), (K, tn))               # all K rows of those columns
    for i in 1:nt.num_tiles(W, 1, (tm, K))         # down the rows of W, tm at a time
        w = nt.load(W, (i, 1), (tm, K))
        nt.store(y, (i, j), muladd(w, xs, zeros(Int32, tm, tn)))
    end
    return nothing
end

W = NPUArray(rand(Int8, 256, 64))
x = NPUArray(rand(Int8, 64, 256))
y = NPUArray{Int32}(undef, 256, 256)
T = nt.Constant((32, 8, 64))

@npu grid = (32,) dense!(y, W, x, T)
Array(y) == Int32.(Array(W)) * Int32.(Array(x))    # true: integer products are exact
```

## Structured IR

Julia infers the types of the kernel, and
[RegionIR](https://github.com/JuliaCompilers/RegionIR.jl) turns the result
into structured code: loops and conditions are nested regions, not jumps.
IRON then replaces the calls of the tile language with operations of its own
dialect, `nputile`.

```julia
IRON.@device_code_structured grid = (32,) dense!(y, W, x, T)
```

```text
tile kernel `dense!`:
IR ^1(%1::typeof(IRON.kernel_entry), %2::typeof(dense!), %3::IRON.NPUTile.TileArray{Int32, 2}, %4::IRON.NPUTile.TileArray{Int8, 2}, %5::IRON.NPUTile.TileArray{Int8, 2}, %6::IRON.NPUTile.Constant{Tuple{Int64, Int64, Int64}, (32, 8, 64)}) {
  %16 = nputile.bid 1 :: Int32
  %17 = julia.call Core.sext_int, Core.Int64, %16 :: Int64
  %18 = nputile.load %5, 1, %17 {shape = (64, 8), step = (64, 8), padding = IRON.PaddingMode.Zero, edge = (:pad, :pad), hold = 0} :: Tile{Int8, Tuple{64, 8}}
  %19 = nputile.size %4, 1 :: Int64
  %20 = julia.call Base.checked_sdiv_int, %19, 32 :: Int64
  %21 = julia.call Base.slt_int, 0, %19 :: Bool
  %22 = julia.call Base.:(===), %21, true :: Bool
  ...                                              (6 more operations of `cld`)
  %29 = julia.call Base.add_int, %20, %28 :: Int64
  %30 = julia.call Base.trunc_int, Int32, %29 :: Int32
  %31 = julia.call Core.sext_int, Core.Int64, %30 :: Int64
  %32 = julia.call Base.sle_int, 1, %31 :: Bool
  #45: %7 = core.if %32 :: Int64 {
    ^16:
      core.yield %31
  } {
    ^17:
      core.yield 0
  }
  %33 = julia.call Base.slt_int, %7, 1 :: Bool
  #48: %8 = core.if %33 :: Bool {
    ^18:
      core.yield true
  } {
    ^19:
      core.yield false
  }
  %34 = julia.call Base.not_int, %8 :: Bool
  #51: core.if %34 {
    ^20:
      #62: scf.for 0, %7, 1 {inclusive = false} {
        ^27(%11::Int64):
          %45 = julia.call Core.Intrinsics.add_int, %11, 1 :: Int64
          %35 = nputile.load %4, %45, 1 {shape = (32, 64), step = (32, 64), padding = IRON.PaddingMode.Zero, edge = (:pad, :pad), hold = 0} :: Tile{Int8, Tuple{32, 64}}
          %36 = nputile.tile 0 :: Tile{Int32, Tuple{32, 8}}
          %37 = nputile.copy %36 :: Tile{Int32, Tuple{32, 8}}
          %38 = nputile.mac %35, %18, %37 {coded = nothing} :: Tile{Int32, Tuple{32, 8}}
          %39 = julia.call Core.sext_int, Core.Int64, %16 :: Int64
          nputile.store %3, %38, %45, %39 {step = (32, 8), edge = (:pad, :pad), overlap = false}
          core.yield
      }
      core.yield
  } {
    ^21:
      core.yield
  }
  core.return nothing
}
```

What to see here:

- **The arguments.** The arrays are `TileArray`s, and the tile sizes
  `(32, 8, 64)` are in the type of the last argument. That is why the shapes
  of the loads are constants.
- **The tile operations.** `nt.bid`, `nt.load` and `nt.store` are
  `nputile.bid`, `nputile.load` and `nputile.store`. `zeros` is
  `nputile.tile 0`, and `muladd` is `nputile.mac`, a multiply-accumulate.
- **The integers.** `nt.bid` and `nt.num_tiles` are `Int32`s. The index of a
  load or store is an `Int`, and `Core.sext_int` converts to it. The host
  computes the indices, so a core does nothing for that.
- **Julia's own code.** `nt.num_tiles` is `cld(size(W, 1), 32) % Int32`, and
  the operations `%20` to `%29` are how Julia computes `cld`. The odd
  `%21 === true` is part of that code as Julia types it. So are the two
  `core.if`s before the loop: `%7` is the last value of the range `1:n`, or 0
  for an empty range, and `if c then true else false` is how Julia's `for`
  asks whether the range is empty. IRON does not tidy this up, because none
  of it runs on a core: all of it depends only on the size of `W`, which the
  host knows when the launch starts.
- **The loop.** Julia's `for i in 1:n` includes its last value. `scf.for`
  runs from 0 up to but not including `%7`, and the body adds 1 to get `i`
  (`%45`). RegionIR writes the loop this way because an exclusive bound of
  `n + 1` could overflow, and a count from 0 cannot.
- **Values, not buffers.** `muladd(w, xs, c)` returns a new tile and leaves
  `c` as it is, so the IR first copies `c` (`nputile.copy`) and then adds
  the product to the copy. The copy costs nothing here. A later step sees
  that `%36` is not used again, and makes `%37` the same memory. A core
  copies only if the original is used afterwards. `nt.insert` and
  `nt.extract` work the same way: they are values in the IR and work in
  place where they can.

## The tiles report

Next, IRON reads the index of every load and store as a sum of grid points,
loop counters and values that are known at launch. From that it knows which
core needs which tile, and in what order.

```julia
IRON.@device_code_tiles grid = (32,) dense!(y, W, x, T)
```

```text
tile kernel `dense!` on the grid (32,):
  load  x         tile 64x8 at (1, nt.bid(1)); depends on nt.bid(1)
      at dense.jl:7; on the stream of its own grid points, used where it arrives
  load  W         tile 32x64 at (t1 + 1, 1); depends on no grid axis; shared along axis 1; 8 tiles along loop 1
      at dense.jl:9; on the stream shared by the cores of a column, used where it arrives; sent once to each column of cores
  store y         tile 32x8 at (t1 + 1, nt.bid(1)); depends on nt.bid(1); 8 tiles along loop 1
      at dense.jl:10; on the stream of results
  the grid is dealt to 8 columns of 4 cores, 1 rounds each
  a core: 7232 of 65536 bytes of memory (7168 for its streams, 0 for 0 tiles it keeps, 64 for the header) and 16384 of stack, or 58048 if its code needs more
  a core is sent 2 values with the header of a stage
  the tile of 32x8 of Int32 made at dense.jl:10 is filled, 1024 bytes
```

- `t1` is the counter of the first loop, from 0. The index of `W` is
  `t1 + 1` and does not depend on the grid point, so a column of four cores
  shares one stream of `W`.
- A core holds two buffers for each stream: 2 x 512 bytes for `x`,
  2 x 2048 for `W` and 2 x 1024 for `y`, which is the 7168 bytes.
- The "2 values" are what the host computes for the cores and sends ahead of
  the data: here, whether the loop runs at all and how often. This is where
  the `cld` arithmetic of the IR ended up.

## MLIR: the design

IRON now emits the whole design in MLIR-AIE's dialects: the cores with their
programs, the object FIFOs between them, and the host's transfers.

```julia
IRON.@device_code_design grid = (32,) dense!(y, W, x, T)     # the cores and FIFOs
IRON.@device_code_sequence grid = (32,) dense!(y, W, x, T)   # the transfers of this launch; builds the design
```

The design has 8500 lines for this kernel. Its structure, for the first
column of the array:

```text
"aie.objectfifo.link"() <{fifoIns = [@own_in1], fifoOuts = [@own1_1, @own2_1, @own3_1, @own4_1], dst_offsets = [0, 512, 1024, 1536], ...}>
"aie.objectfifo.link"() <{fifoIns = [@shared_in1], fifoOuts = [@shared1], ...}>
"aie.objectfifo.link"() <{fifoIns = [@out1_1, @out2_1, @out3_1, @out4_1], fifoOuts = [@out_out1], src_offsets = [0, 256, 512, 768], ...}>
```

These three links are the memory tile of the column. It splits the stream of
tiles of `x` among the four cores, sends the stream of `W` to all four, and
joins their results. It also changes the order of the elements on the way: the
FIFO `own1_1` has `dimensionsToStream` with `<size = 8, stride = 8>, <size = 8,
stride = 64>, <size = 8, stride = 1>`, which reads 8 rows of every column, then
the next 8 rows. The reason is the product below.

Every core runs the same program. This is the first one, with most lines
left out:

```text
%81 = "aie.core"(%0) <{stack_size = 16384 : i32}> ({
  ...
  scf.for %arg0 = %c0 to %c9223372036854775807 step %c1 {          // forever: one launch after the other
    %144 = "aie.objectfifo.acquire"() <{objFifo_name = @own1_1, port = 1 : i32}> : () -> memref<512xi8>
    ...                                                             // read the header of the stage
    scf.for %arg1 = %c-1 to %151 step %c1 {                         // the grid points of this core
      %157 = "aie.objectfifo.acquire"() <{objFifo_name = @own1_1, port = 1 : i32}> : () -> memref<512xi8>
      scf.if %154 {
        scf.for %arg2 = %c0 to %156 step %c1 {                      // the loop of the kernel
          %158 = "aie.objectfifo.acquire"() <{objFifo_name = @shared1, port = 1 : i32}> : () -> memref<2048xi8>
          %159 = "aie.objectfifo.acquire"() <{objFifo_name = @out1_1, port = 0 : i32}> : () -> memref<256xi32>
          ...                                                       // zeros into %159, and its four blocks loaded
          %164:4 = scf.for %arg3 = %c0 to %c8 step %c1 iter_args(%arg4 = %163, %arg5 = %162, %arg6 = %161, %arg7 = %160) -> (vector<64xi32>, vector<64xi32>, vector<64xi32>, vector<64xi32>) {
            %166 = vector.load %157[%165] : memref<512xi8>, vector<64xi8>
            %167 = vector.load %158[%165] : memref<2048xi8>, vector<64xi8>
            %168 = vector.shape_cast %167 : vector<64xi8> to vector<8x8xi8>
            %169 = vector.shape_cast %166 : vector<64xi8> to vector<8x8xi8>
            %170 = vector.shape_cast %arg7 : vector<64xi32> to vector<8x8xi32>
            %171 = vector.contract {...} %169, %168, %170 : vector<8x8xi8>, vector<8x8xi8> into vector<8x8xi32>
            ...                                                     // three more blocks of W
            scf.yield %190, %184, %178, %172 : vector<64xi32>, vector<64xi32>, vector<64xi32>, vector<64xi32>
          }
          ...                                                       // the four blocks stored
          "aie.objectfifo.release"() <{objFifo_name = @shared1, port = 1 : i32, size = 1 : i32}> : () -> ()
          "aie.objectfifo.release"() <{objFifo_name = @out1_1, port = 0 : i32, size = 1 : i32}> : () -> ()
        }
      }
      "aie.objectfifo.release"() <{objFifo_name = @own1_1, port = 1 : i32, size = 1 : i32}> : () -> ()
    }
  }
  "aie.end"() : () -> ()
})
```

- **Loads and stores are FIFO operations.** An `nputile.load` is an
  `acquire` of the next buffer of a stream, and the tile is that buffer.
  Nothing is copied to load it. The `nputile.tile 0` is the buffer of the
  result stream, filled with zeros, and `nputile.store` is its `release`.
- **The kernel's loop is the inner `scf.for`.** Its trip count `%156` comes
  from the header, not from arithmetic on the core.
- **The product is `vector.contract`.** The vector unit multiplies an 8 x 8
  block of `Int8` by another and adds the result to an 8 x 8 block of `Int32`
  in one instruction. Here the memory tile has put `x` and `W` in the order of
  such blocks, 8 rows at a time, so the core multiplies them where they
  arrive, with the sums in registers. The stream of results puts the sums back
  into columns. A kernel that uses the sums in a way that needs columns, such as
  `nt.extract`, gets its tiles in columns, and the core rearranges them itself
  (see [The layouts of tiles](@ref)).

## LLVM IR

`aiecc` lowers the program of each core to LLVM IR and optimizes it. No
public function prints it. To see it, build the design into a directory that
you keep. For a tile kernel that takes internal functions, which may change:

```julia
call = only(IRON.launched_calls(dense!, (y, W, x, T); grid = (32,)))
design = IRON.kernels_design([IRON.analyzed(call)])
IRON.compiled_design(design; workdir = abspath("build"), cache = false)
```

For a [low-level design](@ref "Writing kernels"), `IRON.compile(program;
workdir = dir)` does the same with public functions. The directory then has
`aie.mlir`, `aiecc.log`, the optimized LLVM IR of the cores' program in a file
`peano-opted_*.ll`, and the linked programs. The multiply loop in the `.ll`
file:

```text
211:                                              ; preds = %163, %211
  %212 = phi <32 x i64> [ %207, %163 ], [ %223, %211 ]
  ...                                             ; three more sums, and the counter %216
  %219 = getelementptr i8, ptr %.sroa.7.1232, i20 %218
  %220 = load <16 x i32>, ptr %219, align 64
  %221 = getelementptr i8, ptr %.sroa.492.3225, i20 %218
  %222 = load <32 x i16>, ptr %221, align 64
  %223 = tail call <32 x i64> @llvm.aie2p.I512.I512.ACC2048.mac.conf(<16 x i32> %220, <32 x i16> %222, <32 x i64> %212, i32 776)
  ...                                             ; three more loads and calls of mac.conf
  %239 = add nuw nsw i32 %216, 1
  %exitcond.not = icmp eq i32 %239, 8
  br i1 %exitcond.not, label %240, label %211
```

Each `vector.contract` has become one call of the `mac.conf` intrinsic of the
core: two registers of 512 bits in, and a sum of 2048 bits (64 sums of 32
bits) carried from one iteration to the next. The element types in the
signature are only how LLVM spells the register sizes.

## Assembly

The last step is the code generator for the AIE2P core, `llc`. `aiecc` keeps
no assembly, but you can run the toolchain's `llc` on the `.ll` file:

```julia
toolchain = IRON.AIE_LLVM_Toolchain_jll
ll = only(filter(startswith("peano-opted"), readdir("build")))
llc = setenv(`$(toolchain.artifact_dir)/bin/llc -O2 --march=aie2p --function-sections -filetype=asm build/$ll -o core.s`,
    "LD_LIBRARY_PATH" => join(toolchain.LIBPATH_list, ":"))
run(llc)
```

The multiply loop:

```text
.LBB0_9:
	nopa	;		nopb	;		movs	dj0, r28;		nopx	;		vmov	x3, x1;		nopv
	nopa	;		vldb	 x1, [p4, dj0];		nops	;		add	 r30, r28, r17;		vmov	x2, x10;		vmac	dm1, dm1, x2, x3,r16
	vlda	 x10, [p3, dj0];		nopb	;		nops	;		nopx	;		mov	dj1, r30;		vmac	dm4, dm4, x2, x4,r16
	nopa	;		vldb	 x8, [p4, dj1];		nops	;		add	 r31, r28, r3;		vmov	x7, x8;		nopv
	nopa	;		nopb	;		add	 r8, r28, r5;		mov	dj0, r31;		nops
	vldb	 x6, [p4, dj0];		mov	dj0, r8
	vldb	 x11, [p4, dj0];		add	 r29, r28, r18;		vmov	x4, x11;		vmac	dm2, dm2, x10, x3,r16
.L_LEnd0:
	nopa	;		nopb	;		nops	;		or	 r28, r29, r29;		vmov	x3, x6;		vmac	dm3, dm3, x2, x7,r16
```

How to read it:

- A line is one instruction word. It holds several operations that the core
  runs together, each in a slot of its own, separated by `;`. `nopa`, `nopb`
  and their like are empty slots.
- `vmac dm1, dm1, x2, x3, r16` is the multiply-accumulate: the blocks in the
  registers `x2` and `x3` are multiplied and added to the sums in `dm1`. The
  four `vmac`s of an iteration are the four `mac.conf` calls above.
- `vlda` and `vldb` load the next blocks while the products run.
- `.L_LEnd0` marks the end of a hardware loop: the core repeats the lines
  from `.LBB0_9` to the one after `.L_LEnd0` without a branch instruction.

That is the whole path: the `muladd` of the Julia function is the four
`vmac`s of this loop.
