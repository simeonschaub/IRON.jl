# A second check of the finished code of a design's cores for a fault of Peano.
#
# The vector unit of an AIE2P has registers that say how an instruction reads its operands.
# `crsrsmode` is 0 where a narrowing shift (`vsrs`, or a store that narrows) reads
# an accumulator of 32-bit lanes and 1 where it reads 64-bit lanes; `crupsmode`
# is the same for the way into an accumulator (`vups`). The instructions do not
# name the lanes, so a narrowing under the other mode computes with lanes cut
# differently, and its results are no numbers of the computation at all.
#
# Peano writes the mode before each such instruction reads it. The pass that overlaps the
# iterations of a loop before registers are allocated (LLVM's `MachinePipeliner`)
# keeps a write and its reader in order, but it does not keep the write of another
# stage of the loop from between them: `isValidSchedule` in `MachinePipeliner.cpp`
# only looks at the pairs. A loop body with a `>>` of `Int32` (64-bit lanes) and a
# narrowing to `Int8` (32-bit lanes), four times in an iteration, got a narrowing
# to `Int8` behind the write for the next `>>`.
#
# So the assembly is checked: the mode that reaches each of these instructions, on
# every path, has to be the one its form needs. A design that fails is built again
# with `MODE_FLAGS`. All of this file can go once the toolchain has a Peano that
# keeps such writes apart.
#
# Two more registers are written the same way and are not followed, the sizes of
# the lanes that `vpack` makes and `vunpack` reads (`crpacksize`, `crunpacksize`: 4
# or 8 bits). Peano selects those instructions from its pack intrinsics alone, and
# no core of IRON has them: it emits neither `aievec.pack` nor `aievec.unpack`, and
# it has no lanes of 4 bits, so a core could ask for one size only.

# What leaves that pass out for loops that do not ask for it; the pass after
# register allocation still overlaps iterations, and it knows the registers.
const MODE_FLAGS = ["--Xllc=--aie-enable-prepipeliner=false"]

# The registers that are checked, each with the instructions that read it and the
# intrinsics of Peano that those are selected from. The name of an intrinsic has
# the bits of an accumulator lane (`acc`), the lanes and the bits of the vector.
const MODE_REGISTERS = (
    (
        register = "crsrsmode", reader = r"^(?:vsrs|vst(?:\.[23]d)?\.srs)\.(\d)x\s",
        intrinsic = r"@llvm\.aie2p\.I(?<vector>\d+)\.v(?<lanes>\d+)\.acc(?<acc>\d+)\.srs\(",
    ),
    (
        register = "crupsmode", reader = r"^(?:vups|vld[ab](?:\.[23]d)?\.ups)\.(\d)x\s",
        intrinsic = r"@llvm\.aie2p\.acc(?<acc>\d+)\.v(?<lanes>\d+)\.I(?<vector>\d+)\.ups\(",
    ),
)

# How many cycles later than a narrowing instruction the others read their mode:
# a write in the instruction's own cycle or one of the next ones, fewer than
# that many after it, still counts for it, the right mode and a wrong one alike.
# A load that widens reads memory first and widens then. From Peano's itineraries
# (`AIE2PGenSchedule.td`: the cycle of the operand `crSRSMode` is 1, that of
# `crUPSMode` 2 for `vups` and 8 for `vlda.ups`), and measured on an NPU2 (Strix): a write 6 cycles after the load
# counts and one 7 cycles after it does not, one in the cycle of a `vups` counts
# and one in the cycle of a `vsrs` or of a store that narrows does not.
const LATE_READERS = ("vups" => 1, "vld" => 7)

# The accumulators by their bits, as the names of their registers start.
const ACCUMULATORS = Dict(512 => "bm", 1024 => "cm", 2048 => "dm")

# The modes that the instructions of each form need in the code `ir` of a core: the form is
# how much narrower the lanes of the vector are than those of the accumulator, and the kind
# of accumulator. Both modes for a form are in the code where it cannot be told which
# instruction is which.
function needed_modes(ir::AbstractString, intrinsic::Regex)
    needed = Dict{Tuple{Int, String}, Set{Int}}()
    for line in eachline(IOBuffer(ir))
        occursin("call", line) || continue
        for m in eachmatch(intrinsic, line)
            acc, lanes, vector = parse(Int, m[:acc]), parse(Int, m[:lanes]), parse(Int, m[:vector])
            form = (acc ÷ (vector ÷ lanes), get(ACCUMULATORS, acc * lanes, "?"))
            push!(get!(needed, form, Set{Int}()), acc == 64 ? 1 : 0)
        end
    end
    return needed
end

"""
    mode_faults(assembly, ir) -> Vector{@NamedTuple{line, instruction, register, needed, found}}

The instructions in the `assembly` of a core, as `llc` prints it of the code
`ir`, that read a mode register of the vector unit (see `MODE_REGISTERS`) and are
not known to find the mode they need. `found` are the values that reach the
instruction on any path, `"?"` for one that is not a constant written in this
code. `needed` is the mode the instruction needs, or `nothing` where the code
has instructions of the same form for both modes: those are listed too, since
the assembly does not tell them apart. Nothing cheaper than following Peano's
scheduling would: the instructions of the two modes have the same name and
registers of the same kinds, and they are not in the order of the code.

A write counts for the narrowing instructions after its cycle, as Peano places
them, and for those that read their mode later (`LATE_READERS`) up to as many
cycles later; once a call has gone to its function the mode is not known.
"""
function mode_faults(assembly::AbstractString, ir::AbstractString)
    (; bundles, lines, next, resumed) = assembly_paths(assembly)
    n = length(bundles)
    parts = [map(strip, split(bundle, ';')) for bundle in bundles]
    previous = [Int[] for _ in 1:n]
    for i in 1:n, j in next[i]
        push!(previous[j], i)
    end
    faults = @NamedTuple{line::Int, instruction::String, register::String, needed::Union{Nothing, Int}, found::Vector{String}}[]
    for (; register, reader, intrinsic) in MODE_REGISTERS
        needed = needed_modes(ir, intrinsic)
        readers = [(i, part, match(reader, part)) for i in 1:n for part in parts[i]]
        filter!(r -> r[3] !== nothing, readers)
        isempty(readers) && continue
        # The values a bundle leaves in the register, as bits: 0, 1, and anything else.
        written = map(parts) do bundle
            value = 0
            for part in bundle
                w = match(Regex("^mov[a-z]*\\s+$register\\s*,\\s*(.*)\$"), part)
                w === nothing && continue
                constant = match(r"^#(\d+)$", strip(w[1]))
                value = constant === nothing ? 4 : constant[1] == "0" ? 1 : constant[1] == "1" ? 2 : 4
            end
            value
        end
        reaching, leaving = zeros(Int, n), zeros(Int, n)
        work = collect(1:n)
        while !isempty(work)
            i = popfirst!(work)
            into = reduce(|, (leaving[p] for p in previous[i]); init = isempty(previous[i]) || i in resumed ? 4 : 0)
            out = written[i] == 0 ? into : written[i]
            (into == reaching[i] && out == leaving[i]) && continue
            reaching[i], leaving[i] = into, out
            append!(work, next[i])
        end
        # The values the register can hold when the reader in bundle `i` reads it,
        # `late` cycles after the cycle of the other readers: the last write on
        # each way through those cycles, and what reached `i` where there is none.
        # A way ends where the code does (bundle 0). So it does after the delay slots
        # of a call: what is called runs then, and the mode is not known for the
        # cycles that are left.
        called = Set(i + BRANCH_DELAY for i in 1:n if any(startswith(r"jl\b"), parts[i]))
        function read(i, late)
            ways, ended = [(i, 0)], 0
            for cycle in 1:late
                ways = unique!(
                    [
                        (j, at in called && cycle < late ? 4 : written[at] == 0 ? value : written[at])
                            for (at, value) in ways for j in (isempty(next[at]) ? (0,) : next[at])
                    ]
                )
                for (j, value) in ways
                    j == 0 && (ended |= value == 0 ? reaching[i] : value)
                end
                filter!(way -> way[1] != 0, ways)
            end
            return reduce(|, (value == 0 ? reaching[i] : value for (_, value) in ways); init = ended)
        end
        for (i, part, m) in readers
            accumulator = match(r"\b(bm|cm|dm)[lh]*\d+\b", part)
            form = (parse(Int, m[1]), accumulator === nothing ? "?" : String(accumulator[1]))
            modes = get(needed, form, Set{Int}())
            mode = length(modes) == 1 ? only(modes) : nothing
            late = something(findfirst(l -> startswith(part, l.first), LATE_READERS), 0)
            late == 0 || (late = LATE_READERS[late].second)
            values = read(i, late)
            found = [name for (bit, name) in ((1, "0"), (2, "1"), (4, "?")) if values & bit != 0]
            found == [string(mode)] && continue
            push!(faults, (; line = lines[i], instruction = replace(part, r"\s+" => " "), register, needed = mode, found))
        end
    end
    return sort!(faults; by = f -> f.line)
end

"""
    mode_faults_message(workdir) -> Union{Nothing, @NamedTuple{wrong::Bool, message::String}}

What [`mode_faults`](@ref) finds in the cores that `aiecc` built in `workdir`
and that are checked (see [`checked_code`](@ref)), whose assembly
`close_locks_message` has written there: `nothing` if every
instruction finds its mode. `wrong` says that the mode an instruction needs is
known and that it is not sure to find it: another one reaches it, or one that
is not known. Without `wrong` the instructions only cannot be told apart, and
such a design is built with `MODE_FLAGS` all the same and that code is kept,
also where the first was right.
"""
function mode_faults_message(workdir)
    for file in checked_code(workdir)
        code = joinpath(workdir, file)
        faults = mode_faults(read(assembly_file(code), String), read(code, String))
        isempty(faults) && continue
        at = something(findfirst(f -> f.needed !== nothing, faults), 1)
        fault = faults[at]
        wrong = fault.needed !== nothing
        needs = wrong ? "needs `$(fault.register)` to be $(fault.needed)" : "may need either value of `$(fault.register)`"
        return (;
            wrong, message = "`$(fault.instruction)` $needs and finds $(join(fault.found, " or ")), \
            line $(fault.line) of $(assembly_file(code))",
        )
    end
    return nothing
end

"""
    WrongModes <: Exception

An instruction of a core's vector unit finds a mode register with another value
than it needs, also in the build with `MODE_FLAGS`; `message` says which (see
[`mode_faults`](@ref)). [`compile`](@ref) throws it for such a design.
"""
struct WrongModes <: Exception
    message::String
end
Base.showerror(io::IO, err::WrongModes) = print(
    io, "IRON: Peano placed an instruction of the vector unit where its mode register has another \
    value than it needs, with which the core computes wrong values: $(err.message). This is a fault \
    of the compiler; narrowing in one width in a loop avoids it."
)

# The on-disk record that a design has an instruction under a wrong mode in both of its
# builds: the namespace of the object cache, for the message of a `WrongModes`, and what
# the record of the design of `key` is kept under (see `locks_key`).
const MODES_NAMESPACE = "IRON/wrong-modes"
modes_key(key) = ObjCache.keyhash(1, MODES_CHECK, join(MODE_FLAGS, '\0'), key...)

# The number of the check, counted up when it changes what it finds.
const MODES_CHECK = 1
