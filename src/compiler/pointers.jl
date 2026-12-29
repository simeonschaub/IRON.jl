# Pointers that a loop carries, in place of subscripts that it computes.
#
# A load or a store and a step of its address by a constant are one instruction of
# a core. The core compiler makes one where a loop carries a pointer. From
# subscripts it computes the address in each iteration instead, with four
# instructions that each wait for the one before, and such a loop is too long for
# one iteration to start before the last has ended: `max.(a, 0)` of `BFloat16`
# takes 12 cycles a vector with subscripts and 2 with pointers.
#
# `carry_pointers!` rewrites the loops of a core that way, once its code is
# complete: every `scf.for` with accesses to vectors whose subscripts are linear in
# its counter. Accesses to the same address share a pointer. The addresses are the
# same as before.
#
# Accesses that are a constant apart, such as to two columns of one tile, have a pointer each: with one for
# both, a loop of 160 cycles was measured to take 5% more. They share a pointer that is moved by the constant
# where a loop has more addresses than `CARRIED_POINTERS`, as that of a copy of four vectors in an iteration,
# if loads and stores reach all of them (see `in_reach`). Those at addresses from a mask always share (see `is_masked`).

"""
    LinearForm(constant, terms)

The integer `constant + sum(factor * value for (value, factor) in terms)` of a
core, where the values are those that are not computed further here. The terms
are in the order in which the code has them: the hash of a value is another in
each session, and with it the order of a `Dict`, but the code made of the terms
is to be the same, as the cache of designs goes by it.
"""
struct LinearForm
    constant::Int
    terms::Vector{Pair{IR.Value, Int}}
end
LinearForm(constant::Int) = LinearForm(constant, Pair{IR.Value, Int}[])

Base.:*(k::Int, f::LinearForm) =
    k == 0 ? LinearForm(0) : LinearForm(k * f.constant, [v => k * n for (v, n) in f.terms])
function Base.:+(f::LinearForm, g::LinearForm)
    terms = copy(f.terms)
    for (value, factor) in g.terms
        i = findfirst(term -> term.first == value, terms)
        i === nothing ? push!(terms, value => factor) : (terms[i] = value => terms[i].second + factor)
    end
    return LinearForm(f.constant + g.constant, filter!(term -> term.second != 0, terms))
end

# The integer that `value` always is, or `nothing`.
function constant_index(value::IR.Value)
    (IR.is_op_res(value) && IR.name(IR.op_owner(value)) == "arith.constant") || return nothing
    return Int(API.mlirIntegerAttrGetValueInt(IR.getattr(IR.op_owner(value), "value")))
end

is_defined_in(value::IR.Value, block::IR.Block) =
    (IR.is_block_arg(value) ? IR.block_owner(value) : IR.block(IR.op_owner(value))) == block

# `value`, which code of `body` uses, in terms of what is not computed in `body`
# and of the arguments of `body`; `nothing` where it is not linear in these.
function linear_form(value::IR.Value, body::Union{Nothing, IR.Block})
    constant = constant_index(value)
    constant === nothing || return LinearForm(constant)
    (IR.is_block_arg(value) || !is_defined_in(value, body)) && return LinearForm(0, [value => 1])
    op = IR.op_owner(value)
    IR.name(op) in ("arith.addi", "arith.subi", "arith.muli") || return nothing
    a, b = linear_form(IR.operand(op, 1), body), linear_form(IR.operand(op, 2), body)
    (a === nothing || b === nothing) && return nothing
    IR.name(op) == "arith.addi" && return a + b
    IR.name(op) == "arith.subi" && return a + (-1) * b
    isempty(a.terms) && return a.constant * b
    isempty(b.terms) && return b.constant * a
    return nothing
end

# `(r, m)` for a `value` that is known to be `r` plus some multiple of `m`: the
# counter of a loop from 1 in steps of 16 is `(1, 16)`, a constant `(r, 0)`, and
# a value of which nothing is known `(0, 1)`.
function known_residue(value::IR.Value)
    constant = constant_index(value)
    constant === nothing || return (constant, 0)
    if IR.is_block_arg(value)
        loop = IR.parent_op(IR.block_owner(value))
        (IR.name(loop) == "scf.for" && IR.block_arg_num(value) == 0) || return (0, 1)
        (first, m), (step, n) = known_residue(IR.operand(loop, 1)), known_residue(IR.operand(loop, 3))
        return (first, gcd(m, step, n))
    end
    op = IR.op_owner(value)
    if IR.name(op) == "arith.andi"
        mask = constant_index(IR.operand(op, 2))
        return mask === nothing || mask == 0 ? (0, 1) : (0, mask & -mask)
    end
    IR.name(op) in ("arith.addi", "arith.subi", "arith.muli") || return (0, 1)
    (a, m), (b, n) = known_residue(IR.operand(op, 1)), known_residue(IR.operand(op, 2))
    IR.name(op) == "arith.addi" && return (a + b, gcd(m, n))
    IR.name(op) == "arith.subi" && return (a - b, gcd(m, n))
    return (a * b, gcd(a * n, b * m, m * n))
end

function is_multiple(form::LinearForm, k::Int)
    rest = form.constant
    for (value, factor) in form.terms
        r, m = known_residue(value)
        rest += factor * r
        (factor * m) % k == 0 || return false
    end
    return rest % k == 0
end

"""
    LaneAccess

A `vector.load` or `vector.store`, `op`, at `offset` bytes from the start of the
buffer `base`.
"""
struct LaneAccess
    op::IR.Operation
    base::IR.Value
    offset::LinearForm
end

# The type of the vector that a `vector.load` or a `vector.store` moves.
accessed_type(op::IR.Operation) = IR.type(IR.name(op) == "vector.load" ? IR.result(op, 1) : IR.operand(op, 1))

# The access that `op` of `body` is, if its address is linear and known to be a
# multiple of `lane_alignment`. The core compiler takes an access at any other address
# apart, by its subscripts, and a load or a store through a pointer states the alignment.
function lane_access(core::CoreContext, op::IR.Operation, body::Union{Nothing, IR.Block})
    first_index = IR.name(op) == "vector.load" ? 2 : IR.name(op) == "vector.store" ? 3 : return nothing
    type = accessed_type(op)
    bytes = element_bytes(type)
    (ndims(type) == 1 && bytes !== nothing) || return nothing

    tile = IR.operand(op, first_index - 1)
    # A view that a branch gave starts where only its type says (see `view_base`).
    haskey(core.views, tile) || !is_strided(tile) || return nothing
    base, start = get(core.views, tile, (tile, 0))
    is_defined_in(base, body) && return nothing
    offset = start isa Int ? LinearForm(start) : linear_form(start, body)
    offset === nothing && return nothing
    stride = 1
    for d in ndims(IR.type(tile)):-1:1
        subscript = linear_form(IR.operand(op, first_index + d - 1), body)
        subscript === nothing && return nothing
        offset += stride * subscript
        stride *= size(IR.type(tile), d)
    end
    offset = bytes * offset
    is_multiple(offset, lane_alignment(type)) || return nothing
    return LaneAccess(op, base, offset)
end

# The operations in `block` and in the regions of these, each after those in it.
function nested_operations!(found::Vector{IR.Operation}, block::IR.Block)
    for op in block
        for region in op, inner in region
            nested_operations!(found, inner)
        end
        push!(found, op)
    end
    return found
end

# The operation that `new` makes, before `op`: its result.
before!(op::IR.Operation, new::IR.Operation) = (IR.insert_before!(IR.block(op), op, new); IR.result(new, 1))

# The most pointers that a loop is given: a core has eight registers for them.
const CARRIED_POINTERS = 6

function carry_pointers!(ctx::IR.Context, core::CoreContext, body::IR.Block)
    # The loops in a loop come before it.
    for op in nested_operations!(IR.Operation[], body)
        IR.name(op) == "scf.for" && carry_pointers!(ctx, core, op)
    end
    # The other accesses at rows that a mask gives go through a pointer of their own, which says
    # that it is aligned: the core compiler does not find that out, and would load lane by lane.
    for op in nested_operations!(IR.Operation[], body)
        access = lane_access(core, op, nothing)
        access === nothing && continue
        any(is_masked ∘ first, access.offset.terms) || continue
        through_pointer!(ctx, op, start_pointer!(ctx, op, access.base, access.offset, nothing))
    end
    return nothing
end

is_defined_in(::IR.Value, ::Nothing) = false

# Whether `value` is computed from an `arith.andi`.
function is_masked(value::IR.Value)
    IR.is_op_res(value) || return false
    op = IR.op_owner(value)
    IR.name(op) == "arith.andi" && return true
    return IR.name(op) in ("arith.addi", "arith.subi", "arith.muli") && any(is_masked, IR.operands(op))
end

# What the accesses that share a pointer have in common: the buffer and all of the offset but its constant,
# and that constant too if accesses that are a constant apart have pointers `apart`.
function pointer_key(access::LaneAccess, apart::Bool)
    terms = Dict(access.offset.terms)
    return access.base, terms, apart && !any(is_masked, keys(terms)) ? access.offset.constant : 0
end

# Whether a pointer to the first of `accesses` reaches all of them: a load or a store takes a constant of up to
# seven vectors with its pointer. For any that is further, the core computes an address in a register of its own.
function in_reach(accesses::Vector{LaneAccess})
    first_offset = minimum(access.offset.constant for access in accesses)
    return all(access -> access.offset.constant - first_offset <= 7 * lane_alignment(accessed_type(access.op)), accesses)
end

function carry_pointers!(ctx::IR.Context, core::CoreContext, loop::IR.Operation)
    body = IR.first_block(IR.region(loop, 1))
    counter, step = IR.argument(body, 1), constant_index(IR.operand(loop, 3))
    step === nothing && return nothing
    accesses = LaneAccess[]
    for op in body
        access = lane_access(core, op, body)
        access === nothing && continue
        terms = map(first, access.offset.terms)
        # An offset from another value that the loop carries is not known before it.
        counter in terms && !any(v -> v != counter && is_defined_in(v, body), terms) && push!(accesses, access)
    end
    apart = length(unique(access -> pointer_key(access, true), accesses)) <= CARRIED_POINTERS
    keys = [pointer_key(access, apart) for access in accesses]
    groups = [accesses[findall(==(key), keys)] for key in unique(keys)]
    1 <= length(groups) <= CARRIED_POINTERS && (apart || all(in_reach, groups)) || return nothing

    starts, nexts = IR.Value[], IR.Value[]
    yield = IR.terminator(body)
    for group in groups
        base, terms = first(group).base, first(group).offset.terms
        nearest = minimum(access.offset.constant for access in group)
        push!(starts, start_pointer!(ctx, loop, base, LinearForm(nearest, terms), counter))
        pointer = IR.push_argument!(body, pointer_type(ctx); location = IR.location(loop))
        for access in group
            through_pointer!(ctx, access.op, moved_pointer!(ctx, access.op, pointer, access.offset.constant - nearest))
        end
        push!(nexts, moved_pointer!(ctx, yield, pointer, step * Dict(terms)[counter]))
    end

    IR.insert_before!(body, yield, scf.yield([IR.operands(yield); nexts]; location = IR.location(yield)))
    IR.rmfromparent!(yield)
    API.mlirBlockDetach(body)
    lower, upper, by, inits... = IR.operands(loop)
    carrying = scf.for_(
        lower, upper, by, IR.Value[inits; starts];
        region = region(body), results = IR.Type[IR.type(v) for v in [inits; starts]], location = IR.location(loop),
    )
    IR.insert_before!(IR.block(loop), loop, carrying)
    for i in eachindex(inits)
        API.mlirValueReplaceAllUsesOfWith(IR.result(loop, i), IR.result(carrying, i))
    end
    # A tile that the loop carries may be what views of tiles are of.
    renewed = Dict{Any, IR.Value}(IR.result(loop, i) => IR.result(carrying, i) for i in eachindex(inits))
    isempty(renewed) || map!(((base, start),) -> (get(renewed, base, base), get(renewed, start, start)), values(core.views))
    IR.rmfromparent!(loop)
    return nothing
end

# The pointer to `offset` bytes after the start of `base`, before `loop`, where the
# `counter` of the loop is its lower bound. The bytes are added to the pointer and not to
# the address as a number, whose sums the core compiler cannot always make a pointer of.
function start_pointer!(ctx::IR.Context, loop::IR.Operation, base::IR.Value, offset::LinearForm, counter::Union{Nothing, IR.Value})
    at, index = IR.location(loop), IR.IndexType(; context = ctx)
    i64(value) = before!(loop, arith.index_cast(value; out = parse(IR.Type, "i64"; context = ctx), location = at))
    address = before!(loop, memref.extract_aligned_pointer_as_index(base; aligned_pointer = index, location = at))
    pointer = before!(loop, create_op("llvm.inttoptr", at; operands = IR.Value[i64(address)], results = IR.Type[pointer_type(ctx)]))
    bytes = offset.constant
    for (value, factor) in offset.terms
        value = value == counter ? IR.operand(loop, 1) : value
        known = constant_index(value)
        if known !== nothing
            bytes += factor * known
            continue
        end
        by = before!(loop, arith.constant(; value = IR.Attribute(factor, index), location = at))
        term = i64(before!(loop, arith.muli(value, by; result = index, location = at)))
        pointer = before!(loop, pointer_step_op(ctx, IR.Value[pointer, term], STEP_OPERAND, "i8"))
    end
    return moved_pointer!(ctx, loop, pointer, bytes)
end

# The pointer `bytes` after `pointer`, before `op`.
moved_pointer!(ctx::IR.Context, op::IR.Operation, pointer::IR.Value, bytes::Int) =
    bytes == 0 ? pointer : before!(op, pointer_step_op(ctx, IR.Value[pointer], Int32(bytes), "i8"))

# The access `op` made through `pointer` instead.
function through_pointer!(ctx::IR.Context, op::IR.Operation, pointer::IR.Value)
    at = IR.location(op)
    if IR.name(op) == "vector.load"
        loaded = before!(op, pointer_load(ctx, pointer, IR.type(IR.result(op, 1)), at))
        API.mlirValueReplaceAllUsesOfWith(IR.result(op, 1), loaded)
    else
        IR.insert_before!(IR.block(op), op, pointer_store(ctx, IR.operand(op, 1), pointer, at))
    end
    IR.rmfromparent!(op)
    return nothing
end
