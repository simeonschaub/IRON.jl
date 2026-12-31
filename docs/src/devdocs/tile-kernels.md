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

[From Julia to the NPU](@ref) shows what each step produces for one kernel.

What a kernel is written with (`language.jl`, `quantized.jl`, `integers.jl`,
`strips.jl`) is the module [`IRON.NPUTile`](@ref), `nt` in what follows. The
compiler and the launches are IRON's. `NPUTile.jl` declares the functions that the compiler gives their
methods, such as `nt.report`.

The front end follows cuTile.jl's: inference with IRON's interpreter, which
inlines everything but the intrinsics; `RegionIR.code_structured` with the
profile `:single_exit`; a pass that turns the surviving intrinsic calls into
operations of a dialect; and a checked layer on the IR.

## The dialect

A kernel's IR is Julia code with these operations in it:

| kind | operands | attributes | result |
|:--|:--|:--|:--|
| `nputile.bid` | `axis`, `points...` | | the grid point along `axis`, from 1; only in a kernel with more than two axes, those past the first have two numbers more, from which a core computes it (`split_dealt_axes!`) |
| `nputile.num_blocks` | `axis` | | the points of the grid along `axis` |
| `nputile.size` | `array`, `axis` | | the size of the array along `axis` |
| `nputile.overlap` | `array`, `axis`, `length` | | the elements that the last tile of `length` along `axis` shares with the one before, 0 where a launch pads it |
| `nputile.load` | `array`, `index...` | `shape`, `step`, `padding`, `edge` | a tile |
| `nputile.store` | `array`, `tile`, `index...` | `step`, `edge` | |
| `nputile.tile` | `fill...` | | a new tile of the core's, of the result's type, with every element `fill` if it is given |
| `nputile.mac` | `a`, `b`, `c` | `coded` | `c` with `a * b` added to it, in the memory of `c` |
| `nputile.extract` | `tile`, `index...` | | the part of `tile` of the result's shape at `index`, where it is in the memory of `tile` |
| `nputile.insert` | `tile`, `value`, `index...` | | `tile` with that part replaced by `value`: in the memory of `tile` where `tile` is not used afterwards, in a copy otherwise |
| `nputile.copy` | `tile` | | a new tile of the core's with the elements of `tile` |
| `nputile.move` | `tile`, `into...` | | the result of a broadcast: `tile`, which it was computed in, or the memory of one of its operands `into` |
| `nputile.carry` | `tile`, `into` | | what a loop keeps of `tile` for its next iteration, in the tile `into` that the iteration started with |

How the language maps to the operations:

- `muladd(a, b, c)` and `a * b` are `nputile.mac` into a copy of `c`: one
  operation for all element types, whose code the lowering chooses
  (`mac_code!`). The attribute `coded` says what `a` holds if it is a tile in
  low precision.
- `zeros`, `ones` and `fill` are `nputile.tile` with the element to fill it
  with, so that the plan knows a tile of zeros.
- A part that is not contiguous, as the first rows of a matrix, is the second
  factor of `nputile.mac` only.
- Everything else that a kernel does with tiles (broadcasts, reductions,
  `reshape`) is Julia code in `language.jl` that is inlined, down to the
  vector intrinsics of the core compiler. That code writes into tiles, and a
  function without `!` writes only into a tile it made: a new one
  (`nputile.tile`) or a copy of an argument (`nputile.copy`).

A tile is a [`Tile`](@ref): the kernel compiler needs no second notion of one.
The one new intrinsic of the core compiler is `tile_view`, a
`memref.reinterpret_cast` with an offset that may be known at run time only.

The layer `TileKernelLayer` (`RegionIR.setlayer!`) checks what the later steps
rely on: `array` operands are arguments of the kernel, `axis` and the
attributes are constants, a stored tile has the element type of its array.

The stages of a tile program are a list of calls (`TileCall`), and the check
that a launch fits raises instead of splitting.

## The index analysis

`tile_kernel` reads the operands of every load and store as an `Affine`: a sum
of constant multiples of a `GridAxis`, of the `LoopCounter`s of the `scf.for`
loops around the access, and of `LaunchValue`s. A launch value is one that the
host can compute when a launch starts: constants, integer arguments, sizes,
grid extents, and arithmetic and conditions on those. What is computed from one
`nt.bid` past the first and launch values in another way, such as
`cld(nt.bid(2), H)`, is a `PointValue`. A launch computes it for every point of the
axis, splits the axis where the values of an index stop growing evenly, and
continues with the grid that has the parts as axes, and with the indices as sums
over those (`split_points`). Anything else is
collected as a problem with its source line, and all problems are thrown
together.

The accesses are kept in the order the kernel makes them, as a tree of
`AccessNode`, `LoopNode` and `BranchNode`. That order is the order of the
objects on a stream.

The bounds of a loop and a condition may also be computed from the counters of the
loops around them and from the grid axes past the first: `KernelLoop` and `Condition` have
those in `along`. A launch then evaluates them for every iteration of these loops at every
point of these axes (`loop_runs`), and an access has the least and the greatest index of all
of them. `trips` of a plan has the most iterations of each loop, and the transfers ask
`loop_trips` for those at one point, in one iteration of the loops around it. Both sides
count from the same operands of the kernel's code, the host for the
transfers and a core for its loop: a core that counted otherwise would wait forever.

For a launch, `plan_launch` evaluates the launch values and the trip counts of
the loops, and gives a `TileMapping` for every access: the grid axes it
depends on, the loops it steps along, and the padded size of its array.
`tile_origin` and `tile_stride` are the closed forms that the transfers are
built from. `check_views` rejects a view with an affine offset that reaches
past its tile.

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

### Fills that nothing reads

A kernel makes the tile that it puts parts into with `zeros`. `drop_fills!`
(`src/tile/fills.jl`) makes a tile without contents of it if every element is
replaced before it is read. It goes through the kernel once for every iteration of
its loops, and notes the elements that `nputile.insert` has replaced in each tile
that was filled. Loops whose range is not constant may run or not, and a kernel
of more than `MOST_PASSES` steps is left as it is.

## The code of a core

A core has three streams: its own (`OWN_STREAM`: loads whose index depends on
`nt.bid(1)`), the one its column shares (`SHARED_STREAM`: the other loads)
and its results (`OUT_STREAM`). An object of a stream is as large as the
largest tile that the design moves on it. A smaller tile is the first elements
of an object, and the host pads it.

`core_plan` does not change the kernel's IR. It is the bufferization of the
tile language: tiles are values in what a kernel says, and buffers in what a
core runs. It is done here because this is where buffers are given out and
where views, loops and FIFO objects are known. The plan decides:

- **What a core skips** (`skipped`): the arithmetic of launch values, and what
  only indices are computed from. The host does that. The launch values that
  the remaining code uses (`fields`) reach a core in the header of a stage.
- **Loads.** A loaded tile is the object of its FIFO, used in place, if the
  kernel is done with it before it loads the next tile of that stream.
  Otherwise it is a copy in a buffer of the core.
- **Copies** (`nputile.copy`). A copy is the memory of its operand, and no
  operation of a core at all, if no tile that shares that memory and was made
  before the copy is used after it (`copy_blocker`). A use is any operand of
  an operation: a read and a write both count, and so does one through a view.
  A tile that was made before a loop around the copy is used by the next
  iteration. Otherwise the copy is a tile of its own (`kept`).
- **Results of broadcasts** (`nputile.move`). A broadcast makes a new tile
  unless a loop keeps the result in the tile of an operand, as
  `acc = acc .+ x` does. Then the result is that operand's memory, by the rule
  of the copies. A broadcast reads an element of such an operand before it
  writes that element of its result, so nothing is copied if nothing else of
  the operand's memory is used in between.
- **Carries** (`nputile.carry`). `carry_tiles!` gives every `scf.for` one tile
  for each value it carries, for all its iterations. Mostly the body computes
  the next value in that tile, and the carry is nothing. A value in a tile of
  its own is copied into the carried tile. A loop that swaps tiles, as
  `a, b = b, a`, carries the tiles themselves.
- **New tiles.** A new tile, or a copy that is a tile of its own, is the
  object of the output FIFO if it is stored once, in the region it is made in,
  with no other store in between. Otherwise it is a buffer of the core.
- **Parts.** A contiguous part (`nputile.extract`) stays where it is in the
  memory of its tile. A product that is added to a part and inserted back into
  the same part is computed in place and copies nothing (`insert_back`,
  `part_memory`). A kernel does not change a part in place, nor its tile while
  the part is read (`check_part_writes`).
- **Work tiles** (`work`): the tiles that the code of a product or of a
  layout conversion works in share memory with tiles that are not in use
  while it runs.

A broadcast outside of a loop is never computed in an operand: the new tile
may be the object of the output FIFO, which an operand is not.

Before a broadcast is compiled, `ruled` (`language.jl`) converts the numbers
of each function of the expression to the element type of the first tile among
its operands that is of their kind, which is cuTile.jl's rule.

A core knows nothing of padding modes or of `edge`. The host fills the padded
copy of an array with the value of its mode. For `edge = :overlap`,
`tile_origin` stops at the origin of the tile that ends with the array, and
the array has no padded copy.

For kernels with a method of [`nt.memory_tile_padding`](@ref), `launch_borders`
(`design.jl`) finds the streams whose tiles all have the same rows beyond those of
their arrays. The design then has a `Border` for the stream: the FIFO of its
memory tile adds zeros to every column or leaves out its last rows (`resize` of an
[`ObjectFifo`](@ref)), and `bordered_plan` has the host send and take tiles of the
rows that the array has. A header of a stage goes through the same memory tile, so a core
skips the zeros between its words (`read_header!`).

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
memory of a tile, and `tile_layouts` (`layouts.jl`) walks the code in order
with the layout of every tile:

- a load and a new tile are in columns. A tile of zeros is the same in both
  and takes the layout of its first use;
- `nputile.mac` of `Int8` needs its sums in blocks and leaves them so. Its
  factors, and every other use of a tile, need columns;
- a use that needs the other layout than its tile is in has a conversion
  before it (`in_blocks!`, `in_columns!`), of all of the tile's memory, in
  place;
- a loop starts with every tile in the layout its body leaves it in, so the
  conversion is made once, before the loop, not in every iteration;
- where the arms of a branch leave a tile in different layouts, the arm that
  leaves it in blocks puts it in columns at its end.

`check_layouts` walks the code again with the conversions and checks that
every use sees the layout it needs. `core_plan` runs it on every kernel, so
that a missing conversion is an error and not wrong numbers.

Where the code of a kernel allows it, nothing is converted at all. The tiles
of its products of `Int8` are then in strips of 8 rows: blocks of 8x8 one after
another along the first 8 rows, then along the next. A DMA writes a matrix in
this order with three counters, one for each of its dimensions, so the memory
tile puts the factors in strips on their way to the cores (`strip_view`), a core
multiplies them where they arrive (`mac_strips!`), and its stream of results
puts the sums back in columns. `core_plans` tries this first for the kernels of
a design:

- `strip_streams` finds the streams whose objects are such tiles: the matrices
  of `Int8` on a stream of operands, and those that are stored, all of one size
  and each a whole object;
- `strip_uses` checks the code. A factor or the sums of a product, and what is
  copied from or to them, are in strips from where they are made until their
  last use. So every use has to take strips: a product, a load or a store on
  such a stream, zeros, a copy, or a vector of 16 rows of a column of `Int32` or
  `Float32` that starts with a strip, as those of broadcasts and of the
  functions of `@fuse` do. That vector is loaded as two halves (`strip_load`);
- a product that is added to a new tile of zeros which nothing else reads starts
  its sums at zero in registers, and the zeros are not written (`fresh_sums`);
- the result of a function of the sums is a tile of its own in columns, and
  the stream of results leaves it as it is;
- everything else on a stream in strips goes through the same DMA: the host
  puts the words of headers where it takes them from (`column_word`), and a
  core copies a vector, such as a bias, out of its object word by word
  (`receive_strips!`).

A kernel with a use that needs columns is planned as before, with its sums in
blocks, and so are the other kernels of its design. `JULIA_DEBUG=IRON` shows
which use that was.

### The program of a core

The code of a product (`mac_code!`) is chosen by the types: `mul!`'s for
`BFloat16`, or that of the rows of a part (`mac_part!`); decoding columns of
a tile in low precision as they are multiplied (`mac_decoded!`); and blocks
of `Int8` (`mac_held!`). The kernels of `@fuse` decode a whole tile of weights
before they multiply it (`decoded`), once for all the columns of a group.

The program of a core is `tile_core`. It reads the header of a stage, whose
first word is the kind of the kernel, and runs `run_stage!`, which calls the
kernel once for every round with the grid point of the round. The kernel's
code is the intrinsic `kernel_body!`, whose emission (`emit_tile_op!` in the
core compiler's `emit_op!`) walks the kernel's IR with the plan. The buffers
of a core are a pool that the kernels of a design share (`core_pool`).

## The design and the sequence

For each of the 8 columns, the memory tile splits the stream of the cores' own
into four, broadcasts the shared stream to the four cores, and joins their
results. The grid's first axis is dealt to the columns four points a round
(`tile_shares`): core `r` of a column computes point `base + r + 4 t` in round
`t`. Of a grid of two axes the first has four points, the cores of a column,
and a round is a point of the second (`launch_shares`). The points of
several axes past the first are counted as those of one, and the host computes the
indices of each round (`share_point`); a core does so only in a kernel that computes
with them, and is sent the extents of the axes for it. The rounds of a column
are neighbors along it, unless enough of what the launch moves is in matrices
with long columns: then the columns take the points in turn, so that the shim
tiles access neighboring host memory at the same time (`deals_in_turn`).

**Designs over rows.** In a design whose kernels have two grid axes and load
on the cores' own stream only tiles that depend on the first (`row_kernel`),
the memory tile of one column broadcasts those tiles to the 8 cores of a row,
and the host sends them once per row. `@fuse` makes such a design only for
launches whose stages take up more than half the columns, or of which those
that do save enough bytes (`rows_pay`). It takes at least 4 columns of the array, one
for the tiles of each row.
`rows = false` in the [`IRON.TileOptions`](@ref) switches this off, for measuring.

A design takes up all columns of the array, or the first few of them
(`columns` of the `TileOptions` that it is planned with). The NPU loads
a design again whenever the launch before ran on another one, which takes it about
80 µs for every core of the design, whatever their code. A launch of `@fuse` whose
neighbors in the run have other designs is therefore planned on 4 columns as well,
and runs there if that is estimated to take less with the loading
(`narrow_launch`): in LeNet the convolutions run on 32 cores and the dense layers
on 16.

A stage whose function takes whole columns, such as `softmax`, has no bands to
give the columns of the array. On such a design every core of a row is sent
the columns of `x` of all eight, and computes an eighth of them
([`fused_spread_columns!`](@ref), and [`fused_spread_pass!`](@ref) for columns
that are longer than a tile of the product). Whether a launch is over rows or
over columns is a comparison of their times (`launch_time`), and
`fused_launch(...; rows)` asks for one of the two.

With the `hold` of a load, an object that the host sends for a row is several
tiles of a core, which are `hold` rows of the matrix, and the memory tile cuts
it into them (`held_view`, `strip_view`). Host memory is then read in fewer
and longer runs. It is part of a design, `TileDesign.held`, and used where
every stage of the launch has whole such objects (`launch_held`,
`holds_whole`); the header of a stage is one of them, of which the cores drop
all after its first tile. `@fuse` chooses it for products of `Int8` by its
estimate of their time (`held_forms`).

The system gives an array large pages or small ones, and the results of a
product wait at each change of a page: a column of a tile is a run of bytes of
its own, so tiles of 64 rows change pages twice as often as those of 128. The
estimate counts that (`page_time`). As a design is chosen before the pages of
its arrays are known, the estimate takes an array of 2 MiB or more to be in
large pages and a smaller one in small ones (`array_page`).

Memory tiles of such a design can also keep what the cores of a column share,
the weights of a product, and send it for every group of columns while the host
sends it once (`TileDesign.kept`, and [`link!`](@ref) with `kept`). Their buffer is what
the other streams leave, in two halves: a band of
weights arrives in one while the band before it is sent from the other. How
long a band is and how often it is sent is not part of the design, since the
sequence of a launch programs the memory tiles. `launch_kept` compares what that
costs with the time that the host takes to send the weights again, which is
that of the runs of a column of a tile in host memory. Weights that are stored
turned are read in the rows of a tile. If the memory tile keeps them, the host
sends their columns whole instead, and the memory tile takes them apart into
tiles as it receives them (`kept_whole`). `@fuse` has the same
comparison in its estimate (`int8_kept`, `groups_time`). `keep` of the `TileOptions` turns it off or
on for a measurement.

**The sequence.** `launch_program` builds the runtime sequence of a launch
stage by stage. For each column and stream, `stream_parts` turns the access
tree into parts of a transfer, each an `AccessPattern` on a host buffer. A
loop around a single access becomes a dimension of the pattern where a shim
DMA can walk it (`access_parts`), and the four cores of a column another one.
Parts that follow each other are joined where one pattern walks both, such as
the last part of the weights with those that a loop loads before it
(`joined_parts`).
`Descriptors` keeps the count of buffer descriptors of the shim tiles. There
are four shapes of sequence:

- Where a stage of a column has few parts, each stream is one transfer. The
  sequence waits for the transfer of the results only: the cores have taken
  all that they were sent when their results are complete.
- Otherwise the sequence goes a round at a time, with the stream of the most
  parts in pieces (`round_script`). The columns take turns to start the
  transfers of a round, so that the cores of all columns compute at the same
  time. Where the descriptors run out, it waits for what it sends before it waits
  for results, so that a round is queued while the last one is computed. Rounds
  that have the same parts, each moved on by the same number of elements from one
  round to the next, are one transfer that the shim tile runs up to 64 times
  (`rounds_together`): so an array that a tile is stored to in pieces takes few
  transfers for thousands of grid points. Rounds that go on where the last one ends
  on the other two streams, or the same step further, are one transfer there.
- In a design over rows, what the columns are sent and store in a round is
  started at once, two rounds at a time, and the tiles of the rows follow a few
  parts at a time (`rows_ahead!`). The weights of a product are the same for
  every group of columns, so a round has them as one transfer that is repeated.
  Products of `Int8` of 4096 x 4096 x 4096 took 9.9 ms on NPU2 (Strix) this
  way, and 24.2 ms where each round waited for the one before it, both without
  tiles that a memory tile holds.
  Rounds whose parts only move on by the same number of elements are one
  transfer on each stream here too, up to 64 of them (results that the cores of
  a column store block by block, or a bias next to the weights), unless a part is
  sent more than once in a round. A tile that is less than an object of its
  stream is followed by filler for that, where otherwise only some of the rounds
  had filler after it and the others what follows the tile in the array.
- Where a round has many parts on two streams, the transfers are made in the
  order in which the kernel loads and stores (`ordered_parts`). A transfer
  that is started needs only what was started before it, so the sequence can
  wait for the oldest whenever the shim tile is short of descriptors. `aiecc`
  gives the descriptors of a transfer back only once the transfers started
  before it on the same channel were awaited too, so the header is awaited
  first.

**Element types.** A stream carries the narrowest element type of the tiles on
it. A tile of a wider type (the `Float32` logits of a network whose other
results are `BFloat16`) is sent as its bits (`send!`), and one that is loaded
is copied from its objects the same way (`receive!`), a vector of 64 bytes at
a time.

**The header buffer**, the last host buffer, holds for every stage, column and
core the kind, the rounds, the first grid point and the step, and the fields
(`header_words`), and after them the zeros that pad tiles to objects. A
`Float32` argument of a kernel is a field that the host writes each time the
launch runs. `@fuse` sends a number of `Int32` as one too, by its bits
(`sent_number`).

**Object sizes** (`design_streams`). The objects of a stream are as large as
the largest tile on it. On the shared stream they are a part of that tile
where a much smaller tile is loaded as often (`shared_object_bytes`): the
smaller tile is then not sent with many times its size of padding, and a core
copies the larger from several objects. The objects of results are a part of
the largest tile where fewer stores are then padded (`out_object_bytes`). A
padded tile takes a transfer of its own, and padding was measured to make the
dense layers of a transformer up to three times slower.

Three more facts that the code relies on:

- No transfer leaves its host buffer (`within_buffers`): what lies after the
  memory of an array may be something else.
- A loop that copies or fills a tile stays a loop. The optimizer of a core's
  code would make a copy of more than 2 KB a call of `memcpy`, which was measured
  to take about twenty times as long as the loop, so every build turns that off
  (`CORE_FLAGS`).
- A core's stack is what its buffers leave of its memory, but for
  `TILE_CORE_DATA` bytes for the constants of its code.

**Caches.** `launch_tiles` keeps the compiled design of a set of kernels
(`compiled_tile_design`) and the sequence of a launch by its sizes, grid and
integer arguments. A launch that was made before is found by its kernels,
grids, integers and the sizes of its arrays (`MADE_LAUNCHES`), without
analyzing its kernels again. [`nt.design`](@ref) collects the stages of
several programs, as a launch does, and compiles one design for their kernels.
