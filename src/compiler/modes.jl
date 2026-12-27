# A second check of the finished code of a design's cores for a fault of Peano.
#
# The vector unit has registers that say how an instruction reads its operands.
# `crsrsmode` is 0 where a narrowing shift (`vsrs`, or a store that narrows) reads
# an accumulator of 32-bit lanes and 1 where it reads 64-bit lanes; `crupsmode`
# is the same for the way into an accumulator (`vups`). The instructions do not
# name the lanes, so a narrowing under the other mode computes with lanes cut
# differently, and its results are no numbers of the computation at all.
#
# Peano writes the mode before each such instruction. The pass that overlaps the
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
the assembly does not tell them apart.

A write counts for the instructions after its cycle, as Peano places them.
"""
function mode_faults(assembly::AbstractString, ir::AbstractString)
    (; bundles, lines, next) = assembly_paths(assembly)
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
            into = isempty(previous[i]) ? 4 : reduce(|, (leaving[p] for p in previous[i]); init = 0)
            out = written[i] == 0 ? into : written[i]
            (into == reaching[i] && out == leaving[i]) && continue
            reaching[i], leaving[i] = into, out
            append!(work, next[i])
        end
        for (i, part, m) in readers
            accumulator = match(r"\b(bm|cm|dm)[lh]*\d+\b", part)
            form = (parse(Int, m[1]), accumulator === nothing ? "?" : String(accumulator[1]))
            modes = get(needed, form, Set{Int}())
            mode = length(modes) == 1 ? only(modes) : nothing
            found = [name for (bit, name) in ((1, "0"), (2, "1"), (4, "?")) if reaching[i] & bit != 0]
            found == [string(mode)] && continue
            push!(faults, (; line = lines[i], instruction = replace(part, r"\s+" => " "), register, needed = mode, found))
        end
    end
    return sort!(faults; by = f -> f.line)
end

"""
    mode_faults_message(workdir) -> Union{Nothing, @NamedTuple{wrong::Bool, message::String}}

What [`mode_faults`](@ref) finds in the cores that `aiecc` built in `workdir`,
whose assembly `close_locks_message` has written there: `nothing` if every
instruction finds its mode. `wrong` says that an instruction finds a mode that
is known not to be its own; without it the instructions only cannot be told
apart.
"""
function mode_faults_message(workdir)
    files = filter(f -> startswith(f, OPTIMIZED_CODE) && endswith(f, ".ll"), readdir(workdir))
    for file in files
        code = joinpath(workdir, file)
        isfile(assembly_file(code)) || continue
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

# The number of the check, counted up when it changes what it finds.
const MODES_CHECK = 1

# Whether the cores of the design `mlir` can have instructions for two modes of one
# register: more than one kind of operation on integer vectors that `aiecc` takes through an
# accumulator, which are the narrowing and the widening of the vector dialect, its products,
# and right shifts, products and truncations of vectors. Only such designs are kept under a
# key with `MODES_CHECK`, so that those built before there was the check are built once more
# and the others are not. Every new build is checked, whatever this says.
function mixed_modes(mlir::AbstractString)
    kinds = Set{String}()
    for m in eachmatch(r"aievec\.(srs|ups|mul_elem|mul|matmul|mac_elem|fma_elem)\"?\((.*)", mlir)
        occursin(r"vector<\d+xi\d+>", m[2]) && push!(kinds, string(m[1], last(split(m[2], " : "; limit = 2))))
    end
    for m in eachmatch(r"arith\.(shrsi|muli|trunci)\b.*:\s*(vector<\d+xi\d+>.*)", mlir)
        push!(kinds, string(m[1], m[2]))
    end
    return length(kinds) > 1
end
