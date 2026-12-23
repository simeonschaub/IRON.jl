```@meta
CurrentModule = IRON
```

# The `nputile` dialect and its lowering

A tile kernel goes through six steps, each a file of `src/tile`:

| step | file | from | to |
|:--|:--|:--|:--|
| arguments | `arguments.jl` (`flat_arguments`) | the arguments of a launch | arrays, numbers and constants, and the kernel as a function of those (`RebuiltArguments`), where a struct is among them |
| inference | `analysis.jl` (`tile_kernel_ir`) | a Julia function and argument types | structured IR with calls of the tile intrinsics |
| conversion | `dialect.jl` (`convert_calls!`) | those calls | `nputile` operations, checked by a layer |
| index analysis | `analysis.jl` (`tile_kernel`, `plan_launch`) | the operands of loads and stores | affine indices; for a launch, what every access moves |
| core plan | `lower.jl` (`core_plan`) | the kernel's IR | where every tile is in a core, and the values a core is sent |
| design and sequence | `design.jl`, `launch.jl` | the plans of the kernels of a program; the accesses of a launch | a design of 32 cores; a runtime sequence |

What a kernel is written with (`language.jl`, and `quantized.jl` and
`integers.jl` for matrices in low precision and of `Int8`) and the kernels of the library
(`library.jl`) are the module [`IRON.NPUTile`](@ref), `nt` in what follows;
the compiler and the launches are IRON's and import from it the intrinsics
and the types they read. `NPUTile.jl` declares the functions that the
compiler gives their methods, such as `nt.report`, and `library.jl` is
included into the module last, as it uses what the compiler defines.

The front end follows cuTile.jl's: inference with IRON's interpreter, which
inlines everything but the intrinsics; `structurize` with the profile
`:single_exit`; a pass that turns the surviving intrinsic calls into
operations of a dialect; and a checked layer on the IR.

## The dialect

A kernel's IR is Julia code with these operations in it:

| kind | operands | attributes | result |
|:--|:--|:--|:--|
| `nputile.bid` | `axis` | | the grid point along `axis`, from 1 |
| `nputile.num_blocks` | `axis` | | the points of the grid along `axis` |
| `nputile.size` | `array`, `axis` | | the size of the array along `axis` |
| `nputile.load` | `array`, `index...` | `shape`, `step`, `padding`, `edge` | a tile |
| `nputile.store` | `array`, `tile`, `index...` | `step`, `edge` | |
| `nputile.tile` | `fill...` | | a new tile of the core's, of the result's type, with every element `fill` if it is given |
| `nputile.mac` | `a`, `b`, `c` | `coded` | `c` with `a * b` added to it, in the memory of `c` |
| `nputile.extract` | `tile`, `index...` | | the part of `tile` of the result's shape at `index`, in parts of that shape from 1, where it is in the memory of `tile`; one that is not contiguous, as the first rows of a matrix, is the second factor of `nputile.mac` only |
| `nputile.insert` | `tile`, `value`, `index...` | | `tile` with that part replaced by `value`: in the memory of `tile` where `tile` is not used afterwards, in a copy otherwise |
| `nputile.copy` | `tile` | | a new tile of the core's with the elements of `tile` |
| `nputile.move` | `tile`, `into...` | | the result of a broadcast: `tile`, which it was computed in, or the memory of one of its operands `into` |
| `nputile.carry` | `tile`, `into` | | what a loop keeps of `tile` for its next iteration, in the tile `into` that the iteration started with |

and a launch of `@fuse` has one more, for a stage that a tile kernel runs
(see `src/fuse/tiles.jl`):

| kind | operands | attributes | result |
|:--|:--|:--|:--|
| `nputile.stage` | the arguments of the kernel that a launch gives it, then the extents of the grid | `kernel`, `template`, `arguments`, `axes`, `stores` | the arrays it stores, as they are after it |

`kernel` is the `id` of an analyzed kernel (`kernel_of`). A stage may also be
unresolved: `kernel` is `nothing`, `template` the function to make the kernel
from, and tile sizes may follow the extents of the grid. The verifier takes
that form; nothing makes or resolves it yet.

A product of tiles, `muladd(a, b, c)` and `a * b`, is `nputile.mac` into a
copy of `c` (the intrinsic `tile_mac` into `tile_copy(c)`): one operation of
any element types, whose code the lowering chooses (`mac_code!`). `zeros`,
`ones` and `fill` are `nputile.tile` with the element to fill it with, so that
the plan knows a tile of zeros. `a` is the codes of a tile in low precision,
and the attribute `coded` says of what (`QuantizedTile`, or a tile of
microfloats). A product of parts of tiles is a product of `nputile.extract`s
(`nt.extract`, here at a computed index and of parts that need not divide
their tile), inserted back:

    sums = nt.insert(sums, (1, c), muladd(nt.extract(w, (1, 1), (M, U)), nt.extract(xs, (1, 1), (U, N)), nt.extract(sums, (1, c), (M, N))))

The first `U` columns of `w` and the columns of `sums` are contiguous, and
the plan keeps them where they are in the memory of their tiles. The first
`U` rows of `xs` are not: only a product takes such a part, as its second
factor, and its rows are what it multiplies. The copy that `muladd` makes of
the part of `sums` is that part, because the only later use of `sums` is the
insert of what is computed in that copy, into the same part (`insert_back`),
and the insert is in the memory of `sums` and copies nothing, because its
value is that part already (`part_memory`). The code of a product so needs no
keywords: `U` is the rows of its second factor, and the columns of the sums
the offset of theirs. A kernel does not change a part in place, nor its tile
while the part is read (`check_part_writes`).

Everything else that a kernel does with tiles (broadcasts, reductions,
`reshape`) is Julia code in `language.jl` that is inlined, down to the
vector intrinsics of the core compiler. That code writes into tiles, and a
function without `!` writes only into a tile it made: a new one
(`nputile.tile`), or a copy of an argument (`nputile.copy`, the intrinsic
`tile_copy`). A tile is a [`Tile`](@ref): the kernel compiler needs no second
notion of one. The one new intrinsic of the core compiler is `tile_view`, a
`memref.reinterpret_cast` with an offset that may be known at run time only.

The layer `TileKernelLayer` (`RegionIR.setlayer!`) checks what the later steps
rely on: `array` operands are arguments of the kernel, `axis` and the
attributes are constants, a stored tile has the element type of its array.
`RegionIR.layer_problems` reports what it finds, and `check_clone` lets
`clone!` copy the operations.

The function-level kinds of the `npu` dialect (`npu.map`, `npu.reduce_cols`,
`npu.pool`, `npu.narrow`) stay where they are: they describe what `@fuse`
recorded of an array expression, and a tile kernel has that code as Julia
functions of tiles. The program level, `npu.launch` and `npu.stage`, is
`@fuse`'s as well; the stages of a tile program are a list of calls
(`TileCall`), and the check that a launch fits raises instead of splitting.

## The index analysis

`tile_kernel` reads the operands of every load and store as an `Affine`: a sum
of constant multiples of a `GridAxis`, of the `LoopCounter`s of the `scf.for`
loops around the access, and of `LaunchValue`s, which are the values the host
can compute when a launch starts (constants, integer arguments, sizes, grid
extents, and arithmetic and conditions on those). Anything else is collected
as a problem with its source line, and all problems are thrown together.

The accesses are kept in the order the kernel makes them, as a tree of
`AccessNode`, `LoopNode` and `BranchNode`: that order is the order of the
objects on a stream.

For a launch, `plan_launch` evaluates the launch values and the trip counts of
the loops for the sizes, the grid and the integer arguments, and gives a
`TileMapping` for every access: the grid axes it depends on, the loops it
steps along, and the padded size of its array. `tile_origin` and `tile_stride`
are the closed forms that the transfers are built from.

### Loads that are moved out of loops

A load in a loop whose counter its index does not use is of one tile, which a
launch would send for every iteration. `move_loads!` (`src/tile/motion.jl`)
moves such a load before its loop with `RegionIR.move!` and reads the kernel
again, so that the streams, the buffers and the transfers all follow from
where the load is afterwards.

- The summary of `nputile.load` (`load_summary`) says when that is right. A
  load of an array that the kernel does not store into reads what the array
  holds when the launch starts, wherever it is: it has no memory effect and
  may run where it did not before. It is repeatable if its tile is only read
  (`tile_changer`): not changed in place, copied, carried by a loop, or given
  a part.
- Two arguments may be one array, or share a buffer through `reshape`, which
  only a call knows. A kernel is analyzed as if they did not
  (`TileKernelLayer(true)`), and lists the arguments that a moved load takes
  to be different (`TileKernel.apart`). For a call that gives one buffer for
  two of those, `analyzed` returns the kernel with its loads where they are
  written. The kernels of `@fuse` stages are analyzed that way always.
- A move can cost memory. Before the loop, the tile is in use for all of the
  loop: it may need a buffer of its own where it took turns in one with other
  tiles, or keep an object of its stream that another load of the loop then
  has to leave for a buffer. It can also save some, since the objects of the
  shared stream are sized for the loads in loops first
  (`shared_object_bytes`). So every load is moved alone, a core is planned for
  the kernel as it is then (`planned_bytes`: streams, kept tiles and header),
  and the load is put back if the core is larger than before. A kernel is
  planned once more for every loop that a load is tried on.
- A loop whose range a launch computes is under a condition, that it runs at
  all. A moved load stays under it, so a loop without iterations loads
  nothing, and a load does not leave a second loop around such a loop.

[`@device_code_tiles`](@ref) says of a load that it was moved, and of one that
is still in a loop that does not change its tile, why.

## The code of a core

A core has three streams: its own (`OWN_STREAM`: loads whose index depends on
`nt.bid(1)`), the one its column shares (`SHARED_STREAM`: the other loads)
and its results (`OUT_STREAM`). An object of a stream is as large as the
largest tile that the design moves on it; a smaller tile is the first elements
of an object, and the host pads it.

`core_plan` does not change the kernel's IR. It decides

- `skipped`: the operations a core does not run, because the host does: the
  arithmetic of launch values, and what only indices are computed from;
- `fields`: the launch values that the remaining code uses, which a core reads
  from the header of a stage;
- for every load, whether the tile is the object of its FIFO, used in place,
  or a copy in a buffer of the core. It is used in place if the kernel is done
  with it before it loads the next tile of that stream; `releases` says after
  which operation the object is given back;
- for every `nputile.copy`, whether it is the memory of its operand, and no
  operation of a core at all, or a tile of its own that the operand is copied
  to (`kept`). It is the memory of its operand if no tile that shares that
  memory and was made before the copy is used after it (`copy_blocker`). A
  use is any operand of an operation, so a read and a write both count, and so
  does one through a view. A tile that was made before a loop around the copy
  is used by the next iteration, by the copy itself. The results of the loops
  and branches around the copy are made after it, and a use in the other
  branch of a condition does not follow it. The copies are decided in the
  order of the code, and one that is the memory of its operand is one tile
  with it for everything after: for the copies that follow, for the lifetime
  of a loaded tile, and for a store from the output FIFO;
- for every `nputile.move`, the result of a broadcast (the intrinsic
  `tile_moved`, which names the new tile and the operands of its type),
  whether it is the new tile or the memory of an operand. It is the new tile
  unless a loop keeps the result in the tile of an operand, as
  `acc = acc .+ x` in a loop does, or a branch has made the two one tile: the
  result is then that operand's memory (`moved`), by the rule of the copies. A
  broadcast reads an element of such an operand before it writes that element
  of its result. So if nothing else of the operand's memory is used between
  the new tile and the result, the new tile is that memory too (`aliases`)
  and nothing is copied; otherwise the new tile is a buffer that is copied to
  the operand;
- for every `nputile.carry`, whether it copies. `carry_tiles!` gives every
  `scf.for` a copy of each tile it starts with, ahead of the loop and of the
  condition around a loop that may run no iteration, and a carry of each tile
  it keeps, at the end of its body. A loop so has one tile for all its
  iterations, and what its body computes the next value in is a matter of
  the plan: mostly that same tile, through a copy or a broadcast that is its
  memory, and then the carry is nothing. A value in a tile of its own is
  copied into the carried tile by the carry, and is computed there instead
  if nothing of the carried tile is used after the new tile is made. A carry
  that cannot write the carried tile, because another carry still reads it,
  leaves the loop to carry the tiles themselves, as `a, b = b, a` needs; a
  loop cannot do both, which is an error that says so. The carries that hand
  on a tile the iteration started with come first;
- for every `nputile.tile`, and every copy that is a tile of its own, whether
  it is the object of the output FIFO (it is stored once, in the region it is
  made in, with no other store in between) or a buffer of the core.

- for every `nputile.mac`, and every conversion of a layout (below), the
  tiles its code works in (`work`): those that `mac_work` and `layout_work`
  name, in use while it runs only, so that they share memory with the tiles
  that are not;
- the layout of every tile, and the conversions that keep it right
  (`conversions`, see below).

This is the bufferization of the tile language: tiles are values in what a
kernel says, and buffers in what a core runs. It is done here because this is
where buffers are given out and where views, loops and FIFO objects are known.
A broadcast outside of a loop makes a new tile and is not computed in an
operand: the new tile may be the object of the output FIFO, which an operand
is not. `dest .= ...` says it where it is wanted.

A broadcast is one loop over the vectors of its result (`copyto!` of a
`Broadcasted` in `language.jl`). Before that, `ruled` converts the numbers of
each function of the expression to the element type of the first tile among its
operands that is of their kind, which is cuTile.jl's rule, and reports a
function that has no method for the lanes of its operands. It is a generated
function that writes a line for every function of the expression, so that
inference follows no recursion: the result type of a function inside the
expression, which counts as a tile for the one around it, is asked of
inference with `Base.promote_op`. A number that is converted to or from a
`BFloat16` is a `Splat`, converted as a vector, which is the only way a core
converts one.

The padding mode of a load is an attribute of `nputile.load` and a field of
its `TileAccess`. Nothing on a core depends on it: `launch_parts` takes the
mode of each array from the loads of the stages, and `make_launch` fills the
padded copy of the array with its value.

Nor does a core know of `edge`. `last_origins` finds the largest origin of a
tile along every dimension, which is that of the tile that ends with the array
where tiles overlap, and `tile_origin` stops there. The tiles of a loop up to
that one are a dimension of a pattern, and it is a part of its own
(`steps_evenly`). An array in which tiles overlap has no padded copy, which is
what the templates of `@fuse` use it for: the rows and the columns of a
product need not be whole tiles. A function with arguments that are arrays has
padded rows in the templates over columns, whose cores hold the arguments
whole: the last tile of rows would start within a vector of them.

### Code that a kernel has more than once

A kernel may place its last tiles otherwise than the ones before them, and all
of them otherwise for few columns, as [`fused_bands_groups!`](@ref) does: the
same code is then in a loop, after the loop, and in a loop of the other branch.
Only the host computes where a tile is in its array, so a core does the same
in all three, and has 16 KiB for its code. Where the operations of a branch of
the kernel are the same but for the indices of loads and stores,
[`repeated_code`](@ref) finds it, and the core has them once, in a loop that
runs as often as all of them together (`repeats.jl`). The kernel, its accesses
and the order of its transfers stay as they are.

### The layouts of tiles

A tile is in columns, as a matrix of Julia is, or in blocks of 8x8: every 8
columns are blocks of 8 rows one below the other, each block one column after
another. The vector unit multiplies blocks of `Int8` and adds the product to
a block of `Int32` in one instruction, so the sums of products of `Int8` are
in blocks. Everything else reads columns. The layout is a property of the
memory of a tile, of its class in the plan, and `tile_layouts` (`layouts.jl`)
walks the code in order with the layout of every class:

- a load and a new tile are in columns, a tile of zeros in either: zeros are
  the same in both, and take the layout of their first use;
- `nputile.mac` of `Int8` needs its sums in blocks and leaves them so; its
  factors, and every other use of a tile, need columns. A copy, a broadcast's
  result and a carry are in the layout of what they hold, and a view (a call
  of `tile_view`) and a part (`nputile.extract`) are in that of their tile.
  An insert of a part that is computed in its tile takes either layout; one
  that copies its part needs both in columns;
- a use that needs the other layout than its tile is in has a conversion
  before it (`in_blocks!`, `in_columns!`), of all of the tile's memory, in
  place;
- a loop starts with every tile in the layout its body leaves it in: the
  conversion is made once, before the loop, not in every iteration. A body
  that still leaves a tile otherwise, as one that reads its sums in columns
  and adds products to them, converts it at its end too;
- where the arms of a branch leave a tile in different layouts, the arm that
  leaves it in blocks puts it in columns at its end.

So the sums of a product of the parts of the weights stay in blocks from the
first part to the last, and are put in columns once, for the function of the
stage; a sum that is stored and also added to a bias is put in columns once,
before the first. A part of sums in blocks is whole blocks: columns from a
multiple of 8, a multiple of 8 of them, which is what the templates take.

`check_layouts` walks the code again with the conversions and checks that
every use sees the layout it needs, that a loop's body leaves its tiles as
it starts with them and that the arms of a branch agree; `core_plan` runs it
on every kernel, so that a missing conversion is an error rather than wrong
numbers.

The code of a product (`mac_code!`) is chosen by the types: `mul!`'s for
`BFloat16`, or that of the rows of a part (`mac_part!`); decoding columns of
a tile in low precision as they are multiplied (`mac_decoded!`); and blocks
of `Int8` (`mac_held!`), which puts the factors in blocks on the core.
Products of `BFloat16` of more than 64 rows are compiled as less code where a
design does not fit the program memory of a core otherwise: `built_tile_design`
builds it again with `core_plan(...; compact = true)`.

The program of a core is `tile_core`: it reads the header of a stage, whose
first word is the kind of the kernel, and runs `run_stage!`, which calls the
kernel once for every round with the grid point of the round. The kernel's
code is the intrinsic `kernel_body!`, whose emission (`emit_tile_op!`,
`tile_skipped`, `emit_tile_releases!` in the core compiler's `emit_op!`) walks
the kernel's IR with the plan. The buffers of a core are a pool that the
kernels of a design share (`core_pool`).

## The design and the sequence

The fabric is that of the convolution design: for each of the 8 columns, the
memory tile splits the stream of the cores' own into four, broadcasts the
shared stream to the four cores, and joins their results. The grid's first
axis is dealt to the columns four points a round (`tile_shares`): core `r` of
a column computes point `base + r + 4 t` in round `t`. Of a grid of two axes
the first has four points, the cores of a column, and a round is a point of
the second (`launch_shares`).

A design whose kernels have two grid axes and load on the cores' own stream
only tiles that depend on the first (`row_kernel`) is one over rows: in every
round of every column, the cores of a row are sent the same tiles, so the
memory tile of one of the last four columns (`row_column`), which have the
fewest rounds, broadcasts them to the 8 cores of a row instead. The host sends
the tiles of a round once on each row's stream, repeated for as many rounds as
the column with the most has, or where that does not fit the shim tiles' buffer
descriptors, a round at a time with those of the columns (`rows_by_round!`):
a column takes its row's tiles only as fast as every other column does, so a
round that does not fit either is started in the order of the kernel, and the
sequence waits for a transfer only once all that the kernel takes before it
ends is started. The header of a stage, which
is the same for the cores of a row, goes on that stream too, and each column
gets its rounds as one object on its shared stream (`COLUMN_WORDS`). A core
of a column with fewer rounds takes and drops what its row is sent for the
rest. `@fuse` makes a design over rows only for launches that take up more
than half the columns (`rows_pay`), as the objects of the rows take longer
than they save over fewer. `IRON.TILE_ROWS` switches this off, for measuring.

`launch_program` builds the runtime sequence of a launch stage by stage. For
each column and stream, `stream_parts` turns the access tree into parts of a
transfer, each an `AccessPattern` on a host buffer: a loop around a single
access becomes a dimension of the pattern where a shim DMA can walk it
(`access_parts`), the four cores of a column another one. Where a stage of a
column has few parts, each stream is one transfer; otherwise the sequence goes
a round at a time, with the stream of the most parts in pieces
(`round_script`). The columns take turns to start the transfers of a round, so
that the cores of all columns compute at the same time. `Descriptors` keeps
the count of buffer descriptors of the shim tiles.

Where each stream of a column is one transfer, the sequence waits for the
transfer of the results only: the cores have taken all that they were sent
when their results are complete, so what was sent is freed after it, without
a token of its own.

Where a round has many parts on two streams, the sequence cannot start one
stream whole and wait for pieces of the other. The transfers are then made in
the order in which the kernel loads and stores (`ordered_parts`): a transfer
that is started needs only what was started before it, so the sequence can
wait for the oldest whenever the shim tile is short of descriptors. `aiecc`
gives the descriptors of a transfer back only once the transfers started
before it on the same channel were awaited too, so the header, the first
transfer on the stream of the cores' own, is awaited first.

A stream carries the narrowest element type of the tiles on it: of those that
are stored for the stream of results, and of those that are loaded for the
others. A tile of a wider type (the `Float32` logits of a network whose other
results are `BFloat16`) is sent as its bits, in one object (the method of
`send!` for a tile of another type than the object), and one that is loaded
is copied from its objects the same way (`receive!`), a vector of 64 bytes at
a time; the transfers read and write the objects in the array's elements.

The header buffer, the last host buffer, holds for every stage, column and
core the kind, the rounds, the first grid point and the step, and the fields
(`header_words`), and after them the zeros that pad tiles to objects. A
`Float32` argument of a kernel is a field that the host writes each time the
launch runs (`run_launch`).

The objects of a stream are as large as the largest tile on it
(`design_streams`). On the shared stream they are a part of that tile where a
much smaller tile is loaded as often (`shared_object_bytes`, which weighs a
load by the loops around it): the smaller tile is then not sent with many
times its size of padding, and a core copies the larger from several objects.
The objects of results are a part of the largest tile where fewer stores are
then padded (`out_object_bytes`). A padded tile takes a transfer of its own,
and the tiles of a loop that are whole objects take one together: with
padding, the dense layers of a transformer on a shared design were measured
to take up to three times as long. No transfer leaves its host buffer
(`within_buffers`): what lies after the memory of an array may be something else.
The stores of a copy or a fill are `vmove!`s, a `vector.store` marked
nontemporal: the compiler of a core makes a loop of plain stores a call of
`memcpy` or `memset`, which was measured to take about twenty times as long
as the loop.
A core's stack is what its buffers leave of its memory, but for
`TILE_CORE_DATA` bytes for the constants of its code.

`launch_tiles` keeps the compiled design of a set of kernels
(`compiled_tile_design`) and the sequence of a launch by its sizes, grid and
integer arguments. A launch that was made before is found by its kernels,
grids, integers and the sizes of its arrays (`MADE_LAUNCHES`), without
analyzing its kernels again, and runs with `run_sequence!`, which does not
check the arrays against the program a second time and gives the run only the
host buffers that the launch has arrays for: the driver's work for each of the
16 buffers of the design is a few microseconds of a launch otherwise.
[`nt.design`](@ref) collects the stages of several programs, as a
launch does, and compiles one design for their kernels.

A kernel is compiled for its tile shapes, and the code of all kernels of a
design has to fit the 16 KiB of a core: `examples/transformer_tiles.jl` has
five kernels for a token and five for a text, which fit as two designs and
not as one.
