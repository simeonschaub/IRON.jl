# The NPU instructions of a runtime sequence, read back: what `aiecc` writes as
# `insts.bin` and the host hands to the device with every launch is a
# transaction of register writes for the device's firmware. The format is that
# of `AIETargetNPU.cpp` in MLIR-AIE and of aie-rt's transaction header.

# The operations of a transaction, by the code in the low byte of their first
# word.
const TXN_WRITE = 0x00
const TXN_BLOCKWRITE = 0x01
const TXN_MASKWRITE = 0x03
const TXN_SYNC = 0x80
const TXN_ADDRESS_PATCH = 0x81

"""
    Instruction

One operation of an NPU instruction stream (see [`disassemble`](@ref)): its
`name`, the `words` it is stored as, and what they say as named values.
`write32`, `maskwrite32` and `blockwrite` write `value`, the bits `mask` of it,
or the words `data` to the register at `address`; `address_patch` adds the
address of host buffer `argument`, plus `offset` bytes, to the register at
`address`, which is how a buffer descriptor is pointed at a buffer of the
launch (for the host buffers after the fifth, `aiecc` has the offset of the
address window they are reached through in `offset`, `0x80000000`); `sync` waits for the DMA `channel` of the tile in `column` and `row`
to finish, in `direction` 0 (to the host) or 1 (from it).
"""
struct Instruction
    name::Symbol
    words::Vector{UInt32}
    fields::NamedTuple
end

# The tile a register address is in and its offset there: the column from bit
# 25 and the row from bit 20 of an NPU's address map.
register(address::Integer) = (col = Int(address >> 25), row = Int((address >> 20) & 0x1f), offset = UInt32(address & 0x000fffff))

"""
    disassemble(insts::Vector{UInt32}) -> (header, instructions)

Read the NPU instruction stream `insts` (the `insts` of a
[`CompiledProgram`](@ref) or a [`Sequence`](@ref)): its `header`, the version
of the format, the device's generation, rows, columns and rows of memory tiles,
and the number of operations and of bytes that follow from it; and its
operations, an [`Instruction`](@ref) each.

An operation that this version of IRON does not know is an error that names
it: the stream is that of another `aiecc` than the one IRON was written for.
"""
function disassemble(insts::Vector{UInt32})
    length(insts) >= 4 || error("IRON: an instruction stream has a header of 4 words; got $(length(insts)) words")
    byte(word, i) = Int((word >> (8 * i)) & 0xff)
    header = (
        version = (byte(insts[1], 0), byte(insts[1], 1)), generation = byte(insts[1], 2), rows = byte(insts[1], 3),
        columns = byte(insts[2], 0), memory_rows = byte(insts[2], 1),
        operations = Int(insts[3]), bytes = Int(insts[4]),
    )
    header.bytes == sizeof(insts) || error(
        "IRON: the header of the instruction stream says $(header.bytes) bytes, and \
        the stream has $(sizeof(insts))"
    )
    instructions = Instruction[]
    at = 5
    take(n) = (
        at + n - 1 <= length(insts) || error("IRON: the instruction stream ends within an operation, at word $at");
        words = insts[at:(at + n - 1)]; at += n; words
    )
    while at <= length(insts)
        code = insts[at] & 0xff
        if code == TXN_WRITE
            w = take(6)
            push!(instructions, Instruction(:write32, w, (; address = w[3], value = w[5])))
        elseif code == TXN_MASKWRITE
            w = take(7)
            push!(instructions, Instruction(:maskwrite32, w, (; address = w[3], value = w[5], mask = w[6])))
        elseif code == TXN_BLOCKWRITE
            at + 3 <= length(insts) || error("IRON: the instruction stream ends within an operation, at word $at")
            n = Int(insts[at + 3]) ÷ 4
            n >= 4 || error("IRON: a block write of $(insts[at + 3]) bytes at word $at of the instruction stream")
            w = take(n)
            push!(instructions, Instruction(:blockwrite, w, (; address = w[3], data = w[5:end])))
        elseif code == TXN_SYNC
            w = take(4)
            push!(
                instructions, Instruction(
                    :sync, w, (;
                        column = byte(w[3], 2), row = byte(w[3], 1), direction = byte(w[3], 0),
                        channel = byte(w[4], 3), columns = byte(w[4], 2), rows = byte(w[4], 1),
                    ),
                )
            )
        elseif code == TXN_ADDRESS_PATCH
            w = take(12)
            push!(instructions, Instruction(:address_patch, w, (; address = w[7], argument = Int(w[9]), offset = Int(w[11]))))
        else
            error(
                "IRON: operation $(repr(UInt8(code))) at word $at of the instruction stream \
                is none that this version of IRON reads (those of mlir-aie 1.5: write32, \
                blockwrite, maskwrite32, sync and address_patch)"
            )
        end
    end
    length(instructions) == header.operations || error(
        "IRON: the header of the instruction stream says $(header.operations) \
        operations, and it has $(length(instructions))"
    )
    return header, instructions
end

hex(x::Integer) = "0x" * string(x; base = 16, pad = 8)

function show_register(io::IO, address::Integer)
    r = register(address)
    return print(io, "tile(", r.col, ", ", r.row, ") + 0x", string(r.offset; base = 16, pad = 5))
end

function Base.show(io::IO, i::Instruction)
    f = i.fields
    print(io, rpad(i.name, 14))
    if i.name === :write32
        show_register(io, f.address)
        print(io, " = ", hex(f.value))
    elseif i.name === :maskwrite32
        show_register(io, f.address)
        print(io, " = ", hex(f.value), " & ", hex(f.mask))
    elseif i.name === :blockwrite
        show_register(io, f.address)
        print(io, " = [", join(map(hex, f.data), ", "), "]")
    elseif i.name === :address_patch
        show_register(io, f.address)
        print(io, " += address of host buffer ", f.argument + 1)
        f.offset == 0 || print(io, " + ", f.offset < 2^31 ? "$(f.offset) bytes" : hex(f.offset))
    else
        print(
            io, "tile(", f.column, ", ", f.row, ") channel ", f.channel, f.direction == 0 ? " to the host" : " from the host",
        )
        (f.columns, f.rows) == (1, 1) || print(io, ", ", f.columns, " columns and ", f.rows, " rows")
    end
    return nothing
end
