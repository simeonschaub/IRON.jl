# A check of the finished code of a design's cores for a fault of Peano.
#
# Two lock instructions of a core, `acq` or `rel`, of one lock or of two, have to
# start at least `LOCK_CYCLES` cycles apart; an acquire that comes sooner can pass
# without its object, and the core then computes with old data or waits for ever.
# Peano's scheduler knows the distance, but not across every border of blocks: a
# block is laid out before a loop's header that it goes back to, and what follows
# a header shorter than the pipeline is taken to be free (`initializeBotScoreBoard`
# in `AIEMachineScheduler.cpp`). A release in the last delay slots of the branch
# back can then be too close to the acquire that follows the header.
#
# So a design is checked once it is built, and built again with `LOCK_FLAGS` if it
# has such a pair. All of this file can go once the toolchain has a Peano that
# keeps the distance there too.
const LOCK_CYCLES = 4

# How many cycles after a branch still run before what it goes to.
const BRANCH_DELAY = 5

# What keeps the distance: the last delay slots of a branch stay empty, so what
# follows it is `LOCK_CYCLES` from the last instruction before it that can be a
# lock's. It is not the flag of every build, as every loop has a branch.
const LOCK_FLAGS = ["--Xllc=--aie-reserved-delay-slots=$(LOCK_CYCLES - 1)"]

# How `aiecc` runs Peano's `llc` on the optimized code of a core, other than for
# the kind of file it writes and what its own flags ask for (see `llc_flags`).
const LLC_FLAGS = [
    "--march=aie2p", "--function-sections", "-stack-size-section", "-aie-stack-addrspace=5",
    "--aie2pprelegalizercombiner-disable-rule=combine_concat_unmerge_phis",
]

# The architecture whose assembly the checks of a built design read, and that
# `LLC_FLAGS` are for: that of the cores of an NPU2. The cores of an NPU1 are
# AIE2 (`aie2`). Whether Peano has the faults there, and whether its assembly
# names branches and locks and delays branches as that of AIE2P does, is not
# established, so the code of such cores is not checked.
const CHECKED_ARCHITECTURE = "aie2p"

# The architecture that the code of a core in `file` is for: its target triple.
function code_architecture(file)
    triple = match(r"^target triple = \"([^\"]*)\""m, read(file, String))
    return triple === nothing ? nothing : String(triple[1])
end

"""
    checked_code(workdir) -> Vector{String}

The files of optimized code of the cores that `aiecc` built in `workdir` whose
assembly is checked: those for `CHECKED_ARCHITECTURE`, which
[`write_assembly`](@ref) makes the assembly of. Every check of the assembly of a
design reads these, so that what is checked is decided in one place.
"""
function checked_code(workdir)
    files = filter(f -> startswith(f, OPTIMIZED_CODE) && endswith(f, ".ll"), readdir(workdir))
    isempty(files) && throw(ToolFailure(abspath(workdir), "IRON: aiecc left no optimized code of the cores in $workdir"))
    return filter!(f -> code_architecture(joinpath(workdir, f)) == CHECKED_ARCHITECTURE, files)
end

# The names of the files `aiecc` keeps in its directory: the code of a core, the
# code shared by the cores that differ in names alone, and the latter optimized.
const CORE_CODE = "peano-compat_"
const OPTIMIZED_CODE = "peano-opted_"

# The bundles of the `assembly` of a core, as `llc` prints it, the line of each, and for each
# those that can run next: the one after it, through the delay slots of a branch what the
# branch goes to, and from the end of a hardware loop its start. `resumed` are the bundles
# that run after a call returns: nothing leads to them here, as a call takes its time and
# what it runs is not followed.
function assembly_paths(assembly::AbstractString)
    bundles, lines, labels = String[], Int[], Dict{String, Int}()
    for (number, line) in enumerate(eachline(IOBuffer(assembly)))
        line = strip(first(split(line, "//"; limit = 2)))
        label = match(r"^([.\w$]+):$", line)
        if label !== nothing
            labels[label[1]] = length(bundles) + 1
        elseif !isempty(line) && !startswith(line, '.')
            push!(bundles, line)
            push!(lines, number)
        end
    end
    n = length(bundles)
    next = [i < n ? [i + 1] : Int[] for i in 1:n]
    starts, ends, resumed = Int[], Int[], Int[]
    for (i, bundle) in enumerate(bundles), part in eachsplit(bundle, ';')
        loop = match(r"\b(ls|le)\s*,\s*#([.\w$]+)", part)
        if loop !== nothing && haskey(labels, loop[2])
            push!(loop[1] == "ls" ? starts : ends, labels[loop[2]])
        end
        branch = match(r"^\s*(jz|jnzd|jnz|jl|j|ret)\b(.*)", part)
        (branch === nothing || i + BRANCH_DELAY > n) && continue
        target = match(r"#([.\w$]+)", branch[2])
        to = target === nothing ? nothing : get(labels, target[1], nothing)
        # A call takes longer than the distance, and so does what is after a return.
        after = branch[1] in ("j", "jl", "ret") ? Int[] : next[i + BRANCH_DELAY]
        branch[1] == "jl" && i + BRANCH_DELAY < n && push!(resumed, i + BRANCH_DELAY + 1)
        next[i + BRANCH_DELAY] = to === nothing || to > n ? after : [after; to]
    end
    # The label of a hardware loop's end is at its last bundle.
    for (from, to) in zip(starts, ends)
        max(from, to) <= n && push!(next[to], from)
    end
    return (; bundles, lines, next, resumed)
end

"""
    unfollowed_jumps(assembly) -> Vector{@NamedTuple{line::Int, instruction::String}}

The jumps in the `assembly` of a core that go to an address from a register, as
through a table of a `switch`. `assembly_paths` ends a path there, so what
[`close_locks`](@ref) and [`mode_faults`](@ref) find of such a core is not all
that can run: it cannot be told whether the core is right.
"""
function unfollowed_jumps(assembly::AbstractString)
    jumps = @NamedTuple{line::Int, instruction::String}[]
    for (line, text) in enumerate(eachline(IOBuffer(assembly)))
        for part in eachsplit(first(split(text, "//"; limit = 2)), ';')
            jump = match(r"^\s*(?:jz|jnzd|jnz|j)\b(.*)", part)
            (jump === nothing || occursin('#', jump[1])) && continue
            push!(jumps, (; line, instruction = replace(strip(part), r"\s+" => " ")))
        end
    end
    return jumps
end

# What cannot be followed in the cores that `aiecc` built in `workdir`, whose assembly
# `write_assembly` has written there, or `nothing`.
function unfollowed_jumps_message(workdir)
    for file in checked_code(workdir)
        assembly = assembly_file(joinpath(workdir, file))
        jumps = unfollowed_jumps(read(assembly, String))
        isempty(jumps) || return "`$(first(jumps).instruction)` goes to an address from a register, line $(first(jumps).line) of $assembly"
    end
    return nothing
end

"""
    close_locks(assembly) -> Vector{@NamedTuple{cycles, first, second, line}}

The pairs of lock instructions in the `assembly` of a core, as `llc` prints it,
of which the second can start fewer than `LOCK_CYCLES` cycles after the first, on
any path: through the delay slots of a branch, to where it goes and past it, and
from the end of a hardware loop to its start. `line` is that of the first.
"""
function close_locks(assembly::AbstractString)
    (; bundles, lines, next) = assembly_paths(assembly)
    n = length(bundles)
    locks = [[replace(m.match, r"\s+" => " ") for m in eachmatch(r"\b(?:acq|rel)(?:\.cond)?\s+#?\w+", b)] for b in bundles]
    pairs = @NamedTuple{cycles::Int, first::String, second::String, line::Int}[]
    for i in 1:n
        isempty(locks[i]) && continue
        reached = [i]
        for cycles in 1:(LOCK_CYCLES - 1)
            reached = unique(reduce(vcat, next[reached]; init = Int[]))
            for j in reached, second in locks[j]
                push!(pairs, (; cycles, first = last(locks[i]), second, line = lines[i]))
            end
        end
    end
    return pairs
end

# `ir` without what `aiecc` changes in the code of a core to share it with others.
shared_code(ir) =
    replace(ir, r"^; ModuleID.*"m => "", r"@[\w.$]+" => "@", r", align \d+" => "", r"!\d+" => "!")

# What `llc` is told by the `flags` of `aiecc`: the level of optimization and what
# `aiecc` passes on. `aiecc` takes its options with one dash or two, and their
# values after an `=` or as the next argument; a level also stands right after the `O`.
function llc_flags(flags)
    level, passed, rest = "2", String[], collect(String, flags)
    while !isempty(rest)
        option = match(r"^--?(?:(O)(\d)|(O|Xllc)(?:=(.*))?)$", popfirst!(rest))
        option === nothing && continue
        value = @something(option[2], option[4], isempty(rest) ? "" : popfirst!(rest))
        option[3] == "Xllc" ? push!(passed, value) : (level = value)
    end
    return ["-O$level"; LLC_FLAGS; passed]
end

"""
    write_assembly(workdir, peano; flags = String[])

Write the assembly of the cores that `aiecc` built in `workdir` with the Peano in
`peano` next to their code (see `assembly_file`), for the checks to read. `aiecc`
leaves none, so `llc` is run once more, as `aiecc` with `flags` runs it, on the
optimized code of each different core that is checked (see [`checked_code`](@ref)).
"""
function write_assembly(workdir, peano; flags = String[])
    asyncmap(checked_code(workdir); ntasks = 4) do file
        code = joinpath(workdir, file)
        assembly = assembly_file(code)
        run_tool(llc_command(peano, code, assembly; kind = "asm", flags), string(assembly, ".log"))
    end
    return nothing
end

"""
    close_locks_message(workdir) -> Union{Nothing, String}

What is wrong with the lock instructions of the cores that `aiecc` built in
`workdir`, whose assembly [`write_assembly`](@ref) has written there (see
[`close_locks`](@ref)): the core and the place in its assembly. `nothing` if
every pair keeps its distance.
"""
function close_locks_message(workdir)
    files = checked_code(workdir)
    found = [close_locks(read(assembly_file(joinpath(workdir, file)), String)) for file in files]
    at = findfirst(!isempty, found)
    at === nothing && return nothing
    close = first(found[at])
    shared = joinpath(workdir, chopprefix(files[at], OPTIMIZED_CODE))
    cores = filter(f -> startswith(f, CORE_CODE) && endswith(f, ".ll"), readdir(workdir))
    isfile(shared) || empty!(cores)
    filter!(f -> shared_code(read(joinpath(workdir, f), String)) == shared_code(read(shared, String)), cores)
    names = [chopsuffix(chopprefix(core, CORE_CODE), ".ll") for core in cores]
    return "`$(close.second)` can start $(close.cycles) cycles after `$(close.first)` in core \
        $(isempty(names) ? basename(shared) : join(names, ", ")), line $(close.line) of $(assembly_file(joinpath(workdir, files[at])))"
end

# Where `llc` writes the assembly of the optimized code of a core in the file `code`.
assembly_file(code) = string(first(splitext(code)), ".s")

# The command that makes `output`, assembly (`"asm"`) or an object file (`"obj"`),
# of the optimized code of a core in `input`, as `aiecc` with `flags` does.
function llc_command(peano, input, output; kind, flags = String[])
    # `aiecc()` carries the libraries that Peano's tools need as well.
    return Cmd(`$(joinpath(peano, "bin", "llc")) $(llc_flags(flags)) --filetype=$kind $input -o $output`; env = aiecc().env)
end

# The flags to build a design again with after its checks have found `close`, `modes` and
# `unfollowed` in a build with the flags `added` (see `close_locks_message`,
# `mode_faults_message` and `unfollowed_jumps_message`), or none if that build is kept.
# It is an error if a check still fails that the design was built again for.
function flags_to_add(added, close, modes, unfollowed)
    more = String[]
    (close === nothing && unfollowed === nothing) || LOCK_FLAGS ⊆ added || append!(more, LOCK_FLAGS)
    (modes === nothing && unfollowed === nothing) || MODE_FLAGS ⊆ added || append!(more, MODE_FLAGS)
    isempty(more) || return more
    # What cannot be told from the code is taken to be right without the pass that
    # was seen to break it.
    wrong = modes !== nothing && modes.wrong
    # Of a design that fails both checks, both is said.
    close === nothing || throw(CloseLocks(wrong ? "$close; also, $(modes.message)" : close))
    wrong && throw(WrongModes(modes.message))
    return more
end

"""
    checked_compile(mlir_file; workdir, peano, flags, kwargs...) -> (xclbin, insts)

[`aiecc_compile`](@ref), with two checks of the code of every core: that its lock
instructions keep their distance ([`close_locks`](@ref)), and that each
instruction of the vector unit finds the mode it needs ([`mode_faults`](@ref)). A
design that fails one is built again with `LOCK_FLAGS` or `MODE_FLAGS`, which
cost it some cycles; it is an error if it still fails. A core with a jump that
the checks do not follow ([`unfollowed_jumps`](@ref)) is built with both, and
that code is kept: the flags leave out what was seen to break a core.
"""
function checked_compile(mlir_file; workdir, peano, flags, kwargs...)
    built = aiecc_compile(mlir_file; workdir, peano, flags, kwargs...)
    added = String[]
    while true
        write_assembly(workdir, peano; flags = [flags; added])
        close = close_locks_message(workdir)
        modes = mode_faults_message(workdir)
        unfollowed = unfollowed_jumps_message(workdir)
        more = flags_to_add(added, close, modes, unfollowed)
        isempty(more) && return built
        @debug "IRON: building the design again" more close modes unfollowed
        # Only the code of this build may be there to be checked.
        foreach(f -> startswith(f, OPTIMIZED_CODE) && rm(joinpath(workdir, f)), readdir(workdir))
        append!(added, more)
        built = aiecc_compile(mlir_file; workdir, peano, flags = [flags; added], kwargs...)
    end
    return
end

# The number of the checks that `checked_compile` makes of the assembly of every design,
# counted up when what they find changes: when one is added, refuses a core that it
# accepted before or accepts one that it refused, and with `LOCK_CYCLES`. It is in the
# key of every design (see `design_key`), so that designs built before are built, and
# checked, once more.
const ASSEMBLY_CHECKS = 1

"""
    CloseLocks <: Exception

Two lock instructions of a core are too close together, also in the build with
`LOCK_FLAGS`; `message` says which (see [`close_locks_message`](@ref)). [`compile`](@ref)
throws it for such a design.
"""
struct CloseLocks <: Exception
    message::String
end
Base.showerror(io::IO, err::CloseLocks) = print(
    io, "IRON: Peano placed two lock instructions fewer than $LOCK_CYCLES cycles apart, with which \
    the core can compute wrong values or hang: $(err.message). This is a fault of the \
    compiler; a change of the kernel's code around its loops can avoid it."
)

# The on-disk record that the lock instructions of a design are too close: the
# namespace of the object cache, for the message of a `CloseLocks`.
const LOCKS_NAMESPACE = "IRON/close-locks"

# The message of a failed check as it is kept on disk: without the place in the assembly,
# a file in the directory of the build, which a later session does not have.
kept_message(message) = replace(message, r", line \d+ of \S+\.s\b" => "")

# What the record of the design of `key` (see `design_key`) is kept under. The flags of
# the second build are part of it, so that a design is built again once they change,
# as it is with another number of checks, which is in `key`.
locks_key(key) = ObjCache.keyhash(2, join(LOCK_FLAGS, '\0'), key...)
