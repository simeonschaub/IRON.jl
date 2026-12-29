# Constructors for the `aie` and `aiex` operations used by a dataflow design.
# Enum values mirror include/aie/Dialect/AIE/IR/AIEAttrs.td.

"""
    AIEDevice

Target device. The value is the `device` enum on `aie.device`.
"""
@enum AIEDevice::Int32 begin
    xcvc1902 = 1
    xcve2302 = 2
    xcve2802 = 3
    npu1 = 4
    npu1_1col = 5
    npu1_2col = 6
    npu1_3col = 7
    npu2 = 8
    npu2_1col = 9
    npu2_2col = 10
    npu2_3col = 11
    npu2_4col = 12
    npu2_5col = 13
    npu2_6col = 14
    npu2_7col = 15
end

"""
    TileType

Kind of tile a logical tile is placed on.
"""
@enum TileType::Int32 begin
    CoreTile = 0
    MemTile = 1
    ShimNOCTile = 2
    ShimPLTile = 3
end

"""
    ObjectFifoPort

Which end of an object FIFO a core accesses: `Produce` writes, `Consume` reads.
"""
@enum ObjectFifoPort::Int32 begin
    Produce = 0
    Consume = 1
end

i32(x, ctx) = IR.Attribute(Int32(x), IR.Type(Int32; context = ctx))
loc(ctx) = IR.Location(; context = ctx)

# `aie.device`: the top-level container for a design.
function device_op(ctx, dev::AIEDevice, sym_name::AbstractString, body::IR.Region)
    return create_op(
        "aie.device", loc(ctx);
        regions = [body],
        properties = [
            "device" => i32(Integer(dev), ctx),
            "sym_name" => IR.Attribute(String(sym_name); context = ctx),
        ],
    )
end

# `aie.logical_tile`: a tile for the --aie-place-tiles pass to assign coordinates
# to and rewrite into `aie.tile`. `col` and `row` constrain the placement when
# given; with both the tile is fixed.
function logical_tile_op(
        ctx, tile_type::TileType;
        col::Union{Nothing, Integer} = nothing, row::Union{Nothing, Integer} = nothing,
    )
    properties = Pair{String, IR.Attribute}["tile_type" => i32(Integer(tile_type), ctx)]
    col === nothing || push!(properties, "col" => i32(col, ctx))
    row === nothing || push!(properties, "row" => i32(row, ctx))
    return create_op(
        "aie.logical_tile", loc(ctx);
        results = [IR.IndexType(; context = ctx)],
        properties,
    )
end

# One `#aie<bd_dim_layout_array[...]>`: `(size, stride)` pairs, outermost dimension
# first. Empty is a contiguous transfer.
function bd_dim_layout(dims::AbstractVector{Tuple{Int, Int}})
    return "[" * join(("<size = $s, stride = $t>" for (s, t) in dims), ", ") * "]"
end

# `aie.objectfifo`: a circular buffer from one producer tile to one or more
# consumer tiles. `dims_to_stream` is the access pattern the producer's DMA reads
# each object with, `dims_from_stream` the one every consumer's DMA writes it with;
# both are in elements of the FIFO's type, like the dimensions of `aie.dma_bd`.
function objectfifo_op(
        ctx, sym_name::AbstractString, producer::IR.Value, consumers::Vector{IR.Value},
        elem_type::IR.Type, depth::Integer;
        dims_to_stream::Vector{Tuple{Int, Int}} = Tuple{Int, Int}[],
        dims_from_stream::Vector{Tuple{Int, Int}} = Tuple{Int, Int}[],
        consumer_type::Union{Nothing, IR.Type} = nothing,
        consumer_depth::Integer = depth, repeat::Integer = 1, pads = nothing,
    )
    # `consumerElemType` makes the consumers receive each object as several
    # smaller ones, and `repeat_count` makes the sender send each object that
    # many times.
    optional = Pair{String, IR.Attribute}[]
    consumer_type === nothing || push!(optional, "consumerElemType" => IR.Attribute(consumer_type))
    repeat == 1 || push!(optional, "repeat_count" => i32(repeat, ctx))
    if pads !== nothing
        text = join(("<const_pad_before = $a, const_pad_after = $b>" for (a, b) in pads), ", ")
        push!(optional, "padDimensions" => parse(IR.Attribute, "#aie<bd_pad_layout_array[$text]>"; context = ctx))
    end
    # A single depth applies to both ends; an array gives the producer's and then
    # each consumer's.
    elem_number = consumer_depth == depth ? i32(depth, ctx) : IR.Attribute(
            IR.Attribute[i32(d, ctx) for d in (depth, fill(consumer_depth, length(consumers))...)];
            context = ctx,
        )
    # One access pattern per consumer.
    per_consumer = join(fill(bd_dim_layout(dims_from_stream), length(consumers)), ", ")
    return create_op(
        "aie.objectfifo", loc(ctx);
        operands = IR.Value[producer, consumers...],
        properties = [
            optional...,
            "dimensionsFromStreamPerConsumer" =>
                parse(IR.Attribute, "#aie<bd_dim_layout_array_array[$per_consumer]>"; context = ctx),
            "dimensionsToStream" => parse(
                IR.Attribute,
                "#aie<bd_dim_layout_array$(bd_dim_layout(dims_to_stream))>"; context = ctx
            ),
            "disable_synchronization" => IR.Attribute(false; context = ctx),
            "elemNumber" => elem_number,
            "elemType" => IR.Attribute(elem_type),
            "plio" => IR.Attribute(false; context = ctx),
            "sym_name" => IR.Attribute(String(sym_name); context = ctx),
            "via_DMA" => IR.Attribute(false; context = ctx),
        ],
    )
end

# `aie.objectfifo.link`: relay object FIFOs through the tile they share, a memory
# tile. One input and one output forward each object (to several tiles when the
# output FIFO has several consumers); several outputs split each input object at
# `dst_offsets`; several inputs are joined into each output object at
# `src_offsets`. Offsets are in elements of the split or joined object.
function objectfifo_link_op(
        ctx, inputs::Vector{String}, outputs::Vector{String},
        src_offsets::Vector{Int}, dst_offsets::Vector{Int},
    )
    symbols(names) = parse(IR.Attribute, "[" * join(("@" * n for n in names), ", ") * "]"; context = ctx)
    i64s(xs) = parse(IR.Attribute, "[" * join(xs, ", ") * "]"; context = ctx)
    return create_op(
        "aie.objectfifo.link", loc(ctx);
        properties = [
            "fifoIns" => symbols(inputs),
            "fifoOuts" => symbols(outputs),
            "src_offsets" => i64s(src_offsets),
            "dst_offsets" => i64s(dst_offsets),
        ],
    )
end

# `aie.core`: the program running on a compute tile.
function core_op(ctx, tile::IR.Value, body::IR.Region; stack_size::Integer = 1024)
    return create_op(
        "aie.core", loc(ctx);
        operands = IR.Value[tile],
        results = [IR.IndexType(; context = ctx)],
        regions = [body],
        properties = ["stack_size" => i32(stack_size, ctx)],
    )
end

# `aie.buffer`: a named buffer in the memory of `tile`, which its core addresses
# directly.
function buffer_op(ctx, tile::IR.Value, sym_name::AbstractString, memref_type::IR.Type)
    return create_op(
        "aie.buffer", loc(ctx);
        operands = IR.Value[tile],
        results = [memref_type],
        properties = ["sym_name" => IR.Attribute(String(sym_name); context = ctx)],
    )
end

# `aie.objectfifo.acquire`: take one object from one end of a FIFO. The op returns
# one memref per object acquired. `core` is the `CoreContext` of the core that does, or
# `nothing` in a kernel compiled on its own.
function objectfifo_acquire_op(
        ctx, core, fifo::AbstractString, port::ObjectFifoPort, memref_type::IR.Type,
    )
    return create_op(
        "aie.objectfifo.acquire", loc(ctx);
        results = [memref_type],
        properties = endpoint_properties(ctx, core, fifo, port),
    )
end

# The end of a FIFO that a core works on: the name of the FIFO and which end it is. The
# endpoint of a core that a memory tile's program feeds has a name of its own, and only
# one end.
function endpoint_properties(ctx, core, fifo::AbstractString, port::ObjectFifoPort)
    kept = core === nothing ? nothing : get(core.endpoints, fifo, nothing)
    name = "objFifo_name" => IR.FlatSymbolRefAttribute(something(kept, String(fifo)); context = ctx)
    return kept === nothing ? [name, "port" => i32(Integer(port), ctx)] : [name]
end

# `aie.objectfifo.release`: hand `size` objects back to the FIFO.
function objectfifo_release_op(ctx, core, fifo::AbstractString, port::ObjectFifoPort, size::Integer)
    return create_op(
        "aie.objectfifo.release", loc(ctx);
        properties = [
            endpoint_properties(ctx, core, fifo, port)...,
            "size" => i32(size, ctx),
        ],
    )
end

# `aie.end`: terminator for aie regions.
end_op(ctx) = create_op("aie.end", loc(ctx))

# `aie.runtime_sequence`: the host-side DMA program; its block arguments are the
# host buffers passed at launch.
function runtime_sequence_op(ctx, sym_name::AbstractString, body::IR.Region)
    return create_op(
        "aie.runtime_sequence", loc(ctx);
        regions = [body],
        properties = ["sym_name" => IR.Attribute(String(sym_name); context = ctx)],
    )
end

# `aiex.dma_configure_task_for`: build a DMA task targeting an objectfifo. The task
# runs its buffer descriptor `repeat` times.
function dma_configure_task_for_op(
        ctx, alloc::AbstractString, body::IR.Region;
        issue_token::Bool = false, repeat::Integer = 1,
    )
    properties = Pair{String, IR.Attribute}[
        "alloc" => IR.FlatSymbolRefAttribute(String(alloc); context = ctx),
    ]
    # `issue_token` is a unit-style flag: present means true, absent means false.
    issue_token && push!(properties, "issue_token" => IR.Attribute(true; context = ctx))
    # The attribute counts the repetitions after the first.
    repeat > 1 && push!(properties, "repeat_count" => i32(repeat - 1, ctx))
    return create_op(
        "aiex.dma_configure_task_for", loc(ctx);
        results = [IR.IndexType(; context = ctx)],
        regions = [body],
        properties,
    )
end

# `aie.dma_bd`: one buffer descriptor. `dims` is a list of (size, stride) pairs,
# outermost first, describing the access pattern over `buffer`.
#
# Since mlir-aie #3306 the op takes offset/len/sizes/strides as SSA operands via a
# DynamicIndexList. IRON only ever needs static values, so they go in the
# `static_*` attributes and the buffer is the sole operand -- hence
# `operandSegmentSizes = [1, 0, 0, 0, 0, 0]` over the (buffer, offset, len, sizes,
# strides, bd id) segments. Sizes/strides are emitted only for an actual n-d pattern; a
# plain contiguous transfer is just offset+len.
function dma_bd_op(
        ctx, buffer::IR.Value, dims::Vector{Tuple{Int, Int}}, len::Integer; offset::Integer = 0,
    )
    props = Pair{String, IR.Attribute}[
        "operandSegmentSizes" => parse(IR.Attribute, "array<i32: 1, 0, 0, 0, 0, 0>"; context = ctx),
        "burst_length" => i32(0, ctx),
        "static_offset" => i32(offset, ctx),
        "static_len" => i32(len, ctx),
    ]
    if !isempty(dims)
        sizes = join((s for (s, _) in dims), ", ")
        strides = join((t for (_, t) in dims), ", ")
        push!(props, "static_sizes" => parse(IR.Attribute, "array<i64: $sizes>"; context = ctx))
        push!(props, "static_strides" => parse(IR.Attribute, "array<i64: $strides>"; context = ctx))
    end
    return create_op("aie.dma_bd", loc(ctx); operands = IR.Value[buffer], properties = props)
end

# `aie.next_bd`: ends a buffer descriptor's block and names the one that follows it
# in the chain.
next_bd_op(ctx, dest::IR.Block) = IR.create_operation_common(
    "aie.next_bd", loc(ctx);
    results = IR.Type[], operands = IR.Value[], successors = IR.Block[dest],
    result_inference = false,
)

for (jl_name, op_name) in (
        (:dma_start_task_op, "aiex.dma_start_task"),
        (:dma_await_task_op, "aiex.dma_await_task"),
        (:dma_free_task_op, "aiex.dma_free_task"),
    )
    @eval $jl_name(ctx, task::IR.Value) =
        create_op($op_name, loc(ctx); operands = IR.Value[task])
end
