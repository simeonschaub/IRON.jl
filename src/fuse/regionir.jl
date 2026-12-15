# What the `npu` dialect needs of RegionIR beyond the revision this package is
# pinned to: structural hashing and equivalence of operations with regions, copying
# the body of one IR into another, and a body region that its owner applies. Each
# function here is RegionIR's own where the loaded RegionIR has it, and otherwise a
# version of this package's that does what the dialect needs and no more.

"""
    structural_hash(ir, x = RegionIR.ROOT, h = zero(UInt)) -> UInt

A hash of the operation or region `x` of `ir` that depends on its structure and
not on the numbers of its handles: the kinds, the operands, the attributes, the
types of results and region arguments, and the nested regions. A value defined
outside `x` counts by its type and by where it is first used, a literal by its
value and type.
"""
function structural_hash end

"""
    isequivalent(ir, a, b) -> Bool
    isequivalent(ira, a, irb, b) -> Bool

Whether the operations or regions `a` and `b` have the same structure, as
[`structural_hash`](@ref) sees it: values defined inside them are paired by
position. Values defined outside are the same values in one IR, and in two IRs
are paired by first use and have equal types.
"""
function isequivalent end

"""
    inline!(dst, region, src, args) -> operand

Copy the operations of the root of `src`, the structured code of a Julia
function, to the end of `region` of `dst`, with the arguments of `src` (the
function first) bound to the operands `args`, and return the operand that holds
what `src` returns.
"""
function inline! end

"""
    applied_target(op) -> RegionIR.Target

Where a `yield` from the body of an owner that applies the body to each element
goes: back to the owner, which makes its results of what the body yields.
"""
function applied_target end

@static if isdefined(RegionIR, :structural_hash)
    structural_hash(ir::RegionIR.IR, x = RegionIR.ROOT, h::UInt = zero(UInt)) =
        RegionIR.structural_hash(ir, x, h)
    isequivalent(ir::RegionIR.IR, a, b) = RegionIR.isequivalent(ir, a, b)
    isequivalent(ira::RegionIR.IR, a, irb::RegionIR.IR, b) = RegionIR.isequivalent(ira, a, irb, b)
else
    structural_hash(ir::RegionIR.IR, x = RegionIR.ROOT, h::UInt = zero(UInt)) =
        hash_structure(Numbering(), ir, x, h)
    isequivalent(ir::RegionIR.IR, a, b) = isequivalent(ir, a, ir, b)
    isequivalent(ira::RegionIR.IR, a, irb::RegionIR.IR, b) =
        same_structure(Pairing(ira === irb), ira, a, irb, b)
end

@static if isdefined(RegionIR, :inline!)
    inline!(dst::RegionIR.IR, region::RegionIR.Region, src::RegionIR.IR, args) =
        RegionIR.inline!(dst, RegionIR.at_end(region), src, args)
else
    inline!(dst::RegionIR.IR, region::RegionIR.Region, src::RegionIR.IR, args) =
        copy_root!(dst, region, src, args)
end

@static if isdefined(RegionIR, :applied)
    applied_target(op::RegionIR.Op) = RegionIR.applied(op)
else
    # The pinned RegionIR has no such target. A yield to the owner's completion
    # verifies, and pairs the owner's result with the yielded element, which no
    # pass of this package reads.
    applied_target(op::RegionIR.Op) = RegionIR.completion(op)
end

# --- structure --------------------------------------------------------------------

# The numbers of the values and operations met so far, in the order they are met.
struct Numbering
    values::Dict{RegionIR.Value, Int}
    ops::Dict{RegionIR.Op, Int}
end
Numbering() = Numbering(Dict{RegionIR.Value, Int}(), Dict{RegionIR.Op, Int}())

define!(n::Numbering, v::RegionIR.Value) = (n.values[v] = length(n.values) + 1)

function hash_operand(n::Numbering, ir::RegionIR.IR, o, h::UInt)
    if o isa RegionIR.Value
        number = get(n.values, o, 0)
        number == 0 || return hash((:value, number), h)
        # Defined outside: its type, and the number it now has.
        return hash((:free, define!(n, o), RegionIR.type(ir, o)), h)
    elseif o isa RegionIR.Literal
        return hash((:literal, typeof(o.value), o.value), h)
    elseif o isa RegionIR.Token
        return hash((:token, get(n.ops, o.op, 0)), h)
    end
    return hash(o, h)
end

function hash_structure(n::Numbering, ir::RegionIR.IR, op::RegionIR.Op, h::UInt)
    n.ops[op] = length(n.ops) + 1
    h = hash(RegionIR.kind(ir, op), h)
    for o in RegionIR.operands(ir, op)
        h = hash_operand(n, ir, o, h)
    end
    h = hash(RegionIR.attributes(ir, op), h)
    for v in RegionIR.results(ir, op)
        define!(n, v)
        h = hash(RegionIR.type(ir, v), h)
    end
    for r in RegionIR.regions(ir, op)
        h = hash_structure(n, ir, r, h)
    end
    return h
end

function hash_structure(n::Numbering, ir::RegionIR.IR, r::RegionIR.Region, h::UInt)
    for a in RegionIR.arguments(ir, r)
        define!(n, a)
        h = hash(RegionIR.type(ir, a), h)
    end
    for op in RegionIR.ops(ir, r)
        h = hash_structure(n, ir, op, h)
    end
    return hash(:end, h)
end

# The values and operations of two structures that stand for each other.
struct Pairing
    # Whether both are of one IR, in which a value defined outside is itself.
    same::Bool
    values::Dict{RegionIR.Value, RegionIR.Value}
    back::Dict{RegionIR.Value, RegionIR.Value}
    ops::Dict{RegionIR.Op, RegionIR.Op}
    # The values defined in the structures.
    inside::Set{RegionIR.Value}
end
Pairing(same::Bool) = Pairing(
    same, Dict{RegionIR.Value, RegionIR.Value}(), Dict{RegionIR.Value, RegionIR.Value}(),
    Dict{RegionIR.Op, RegionIR.Op}(), Set{RegionIR.Value}(),
)

function pair!(p::Pairing, a::RegionIR.Value, b::RegionIR.Value)
    p.values[a] = b
    p.back[b] = a
    push!(p.inside, a)
    return nothing
end

function same_operand(p::Pairing, ira, a, irb, b)
    if a isa RegionIR.Value
        b isa RegionIR.Value || return false
        paired = get(p.values, a, nothing)
        paired === nothing || return paired == b
        # Both are defined outside, or they differ.
        haskey(p.back, b) && return false
        RegionIR.type(ira, a) === RegionIR.type(irb, b) || return false
        (p.same && a != b) && return false
        p.values[a] = b
        p.back[b] = a
        return true
    elseif a isa RegionIR.Literal
        return b isa RegionIR.Literal && a.value === b.value
    elseif a isa RegionIR.Token
        return b isa RegionIR.Token && get(p.ops, a.op, nothing) == b.op
    end
    return a === b
end

function same_structure(p::Pairing, ira, a::RegionIR.Op, irb, b::RegionIR.Op)
    RegionIR.kind(ira, a) == RegionIR.kind(irb, b) || return false
    p.ops[a] = b
    xs, ys = RegionIR.operands(ira, a), RegionIR.operands(irb, b)
    length(xs) == length(ys) || return false
    all(same_operand(p, ira, x, irb, y) for (x, y) in zip(xs, ys)) || return false
    RegionIR.attributes(ira, a) === RegionIR.attributes(irb, b) || return false
    vs, ws = RegionIR.results(ira, a), RegionIR.results(irb, b)
    length(vs) == length(ws) || return false
    for (v, w) in zip(vs, ws)
        RegionIR.type(ira, v) === RegionIR.type(irb, w) || return false
        pair!(p, v, w)
    end
    rs, ss = RegionIR.regions(ira, a), RegionIR.regions(irb, b)
    length(rs) == length(ss) || return false
    return all(same_structure(p, ira, r, irb, s) for (r, s) in zip(rs, ss))
end

function same_structure(p::Pairing, ira, a::RegionIR.Region, irb, b::RegionIR.Region)
    xs, ys = RegionIR.arguments(ira, a), RegionIR.arguments(irb, b)
    length(xs) == length(ys) || return false
    for (x, y) in zip(xs, ys)
        RegionIR.type(ira, x) === RegionIR.type(irb, y) || return false
        pair!(p, x, y)
    end
    ops_a, ops_b = collect(RegionIR.ops(ira, a)), collect(RegionIR.ops(irb, b))
    length(ops_a) == length(ops_b) || return false
    return all(same_structure(p, ira, x, irb, y) for (x, y) in zip(ops_a, ops_b))
end

# --- copying ----------------------------------------------------------------------

# `inline!` for a RegionIR without one. A binding that `src` reads becomes the
# constant it is known to be in the worlds of `src`, and the copies keep their
# flags. `src` has to return at the end of its root.
function copy_root!(dst::RegionIR.IR, region::RegionIR.Region, src::RegionIR.IR, args)
    params = RegionIR.arguments(src, RegionIR.ROOT)
    length(params) == length(args) || throw(
        ArgumentError("the inlined function takes $(length(params)) arguments, the callee included; got $(length(args))")
    )
    values = Dict{RegionIR.Value, Any}(zip(params, args))
    function operand(o)
        o isa RegionIR.Value && return values[o]
        o isa GlobalRef || return o
        c = RegionIR.known_constant(src, o)
        c === nothing && error("IRON: cannot inline a read of $o, which is not a constant")
        return RegionIR.Literal(something(c))
    end
    returned = Ref{Any}()
    function copy_region!(to::RegionIR.Region, from::RegionIR.Region)
        builder = RegionIR.Builder(dst, to)
        for op in RegionIR.ops(src, from)
            k = RegionIR.kind(src, op)
            if k == k"core.return"
                (from == RegionIR.ROOT && !isassigned(returned)) || error(
                    "IRON: cannot inline a function that returns from inside a branch or a loop"
                )
                returned[] = operand(only(RegionIR.operands(src, op)))
                continue
            end
            (RegionIR.isterminator(k) && k != k"core.yield" && k != k"scf.condition") &&
                error("IRON: cannot inline a function with a `$k`")
            regions = RegionIR.regions(src, op)
            new = RegionIR.add!(
                builder, k, map(operand, RegionIR.operands(src, op))...;
                types = Tuple(RegionIR.type(src, v) for v in RegionIR.results(src, op)),
                attributes = RegionIR.attributes(src, op), regions = length(regions),
                flags = RegionIR.flags(src, op),
                region_args = Tuple(Tuple(RegionIR.type(src, a) for a in RegionIR.arguments(src, r)) for r in regions),
            )
            for (v, w) in zip(RegionIR.results(src, op), RegionIR.results(dst, new))
                values[v] = w
            end
            for (r, s) in zip(regions, RegionIR.regions(dst, new))
                for (a, b) in zip(RegionIR.arguments(src, r), RegionIR.arguments(dst, s))
                    values[a] = b
                end
                copy_region!(s, r)
            end
        end
        return nothing
    end
    copy_region!(region, RegionIR.ROOT)
    isassigned(returned) || error("IRON: cannot inline a function that does not return")
    return returned[]
end
