# The macro `@fuse`: what it checks of an expression and makes of it.

# Whether `head` is a dotted operator (`.+`) or a dotted assignment (`.=`, `.+=`).
function isdotted(head::Symbol)
    name = string(head)
    return length(name) > 1 && name[1] == '.' && name != "..." && name != ".."
end

# Whether `ex` defines a function.
function is_definition(ex)
    (Meta.isexpr(ex, :function) || Meta.isexpr(ex, :->)) && return true
    Meta.isexpr(ex, :(=), 2) || return false
    head = ex.args[1]
    while Meta.isexpr(head, :where) || Meta.isexpr(head, :(::))
        head = head.args[1]
    end
    return Meta.isexpr(head, :call)
end

# The heads of what a macro expands to that names no variable: its symbols
# are words of the compiler, as `pop` in `Expr(:inbounds, :pop)`.
const COMPILER_FORMS = (:inbounds, :meta, :boundscheck, :loopinfo, :symbolicgoto, :symboliclabel, :isdefined, :static_parameter, :copyast)

# Whether what `ex` assigns or reads is in a scope of its own, or cannot be seen.
is_opaque(ex) = is_definition(ex) || (
    ex isa Expr && (
        ex.head in (:do, :generator, :comprehension, :typed_comprehension, :macrocall, :quote) || ex.head in COMPILER_FORMS
    )
)

# Whether `ex` is an assignment to variables, plain (`=`) or updating (`+=`), and
# not a broadcast one (`.=`) or a definition.
function is_assignment(ex)
    (ex isa Expr && length(ex.args) == 2 && !is_definition(ex)) || return false
    name = string(ex.head)
    return ex.head === :(=) ||
        (endswith(name, "=") && !isdotted(ex.head) && !(ex.head in (:kw, :(==), :(===), :<=, :>=, :!=, :(!==))))
end

# The variables an assignment to `lhs` assigns: none for `a[i] = x` or `a.f = x`.
assigned_variables(lhs::Symbol) = Symbol[lhs]
function assigned_variables(lhs)
    Meta.isexpr(lhs, :(::), 2) && return assigned_variables(lhs.args[1])
    Meta.isexpr(lhs, :tuple) || return Symbol[]
    return reduce(vcat, map(assigned_variables, lhs.args); init = Symbol[])
end

# Reject what an expression evaluated in a function of its own would do
# differently from the expression where it stands: return from the enclosing
# function, and assign variables other than `exported` that the code after it
# may be meant to see. A loop, a `let` and a `try` are left alone: what they
# assign is their own, or a variable around the expression that the function
# shares.
function check_expression(ex, exported)
    (ex isa Expr && !is_opaque(ex)) || return nothing
    ex.head === :return && error(
        "@fuse: `return` in a fused expression would not return from the function \
        the expression is in. Apply `@fuse` to the function definition instead"
    )
    if exported !== nothing && is_assignment(ex)
        # A variable that a macro made for itself has a name of its own.
        hidden = filter(v -> !startswith(string(v), '#'), setdiff(assigned_variables(ex.args[1]), exported))
        isempty(hidden) || error(
            "@fuse: the assignment to `$(first(hidden))` is nested in the fused \
            expression, which is evaluated in a function of its own, so the variable \
            would not be assigned after it. Make the assignment a statement of a \
            `begin` block that `@fuse` is applied to, or apply `@fuse` to a function \
            definition"
        )
    end
    if ex.head in (:for, :while, :let, :try)
        # What these assign is their own; a `return` in them is none of the
        # enclosing function all the same.
        foreach(arg -> check_expression(arg, nothing), ex.args)
    elseif ex.head === :tuple && any(arg -> Meta.isexpr(arg, :(=), 2) || Meta.isexpr(arg, :parameters), ex.args)
        # A named tuple: `name = value` in it names a field.
        for arg in ex.args
            check_expression(Meta.isexpr(arg, :(=), 2) ? arg.args[2] : arg, exported)
        end
    else
        foreach(arg -> check_expression(arg, exported), ex.args)
    end
    return nothing
end

# What a variable of a fused block that has no value before the block is passed
# into the block's function as.
struct Unassigned end

# A `begin` block as `@fuse` evaluates it. The variables that its statements
# assign go into the function it is evaluated in as arguments, with the values
# they have, and come out of it next to the block's value.
function fused_block(block, mod::Module, source)
    statements = filter(arg -> !(arg isa LineNumberNode), block.args)
    exported = unique(
        reduce(
            vcat, [assigned_variables(st.args[1]) for st in statements if is_assignment(st)];
            init = Symbol[],
        )
    )
    check_expression(block, exported)
    names = setdiff(free_variables(block, mod), exported)
    value = gensym(:value)
    parameters = Expr(:tuple, names..., exported...)
    result(body) = isempty(exported) ? body : Expr(:block, :($value = $body), Expr(:tuple, value, exported...))
    raw = written_function(parameters, Expr(:block, source, result(block)))
    inputs = [
        Expr(:if, Expr(:macrocall, Symbol("@isdefined"), LineNumberNode(0), v), v, Unassigned())
            for v in exported
    ]
    call = :($fused($raw, $(names...), $(inputs...)))
    isempty(exported) && return call
    # An assignment evaluates to its right-hand side, whose first element is the
    # block's value.
    return :($first($(Expr(:(=), Expr(:tuple, :_, exported...), call))))
end

# The names that the arguments of a definition with the signature `head` give
# the body, those of an argument that the signature takes apart included, or
# `nothing` if the signature is not understood.
function argument_names(head)
    while Meta.isexpr(head, :where) || (Meta.isexpr(head, :(::), 2) && Meta.isexpr(head.args[1], (:call, :where, :tuple)))
        head = head.args[1]
    end
    given = Meta.isexpr(head, :call) ? head.args[2:end] : Meta.isexpr(head, :tuple) ? head.args : Any[head]
    names = Symbol[]
    function name!(arg)
        (Meta.isexpr(arg, :parameters) || Meta.isexpr(arg, :tuple)) && return all(name!, arg.args)
        (Meta.isexpr(arg, :kw) || Meta.isexpr(arg, :...) || Meta.isexpr(arg, :(=))) && return name!(arg.args[1])
        Meta.isexpr(arg, :(::), 1) && return true
        Meta.isexpr(arg, :(::), 2) && return name!(arg.args[1])
        arg isa Symbol || return false
        arg === :_ || push!(names, arg)
        return true
    end
    all(name!, given) || return nothing
    return allunique(names) ? names : nothing
end

# The function that an expression under `@fuse` is as it is written, for the
# pass over typed code. An anonymous function in the body of a function with
# keyword arguments is named by a number only, so there it gets the name that
# one in `name` would have.
function written_function(parameters, body, name = nothing)
    name === nothing && return Expr(:->, parameters, body)
    return Expr(:function, Expr(:call, Symbol("#", name, "##0"), parameters.args...), body)
end

# The name of the function that the signature `head` defines, if it takes
# keyword arguments and has a plain name.
function keyword_function(head)
    while Meta.isexpr(head, :where) || (Meta.isexpr(head, :(::), 2) && Meta.isexpr(head.args[1], (:call, :where)))
        head = head.args[1]
    end
    (Meta.isexpr(head, :call) && length(head.args) >= 2 && Meta.isexpr(head.args[2], :parameters)) || return nothing
    return head.args[1] isa Symbol ? head.args[1] : nothing
end

# The body of a definition under `@fuse`: as it is written, as a function of
# the arguments of the definition, for the pass over typed code (see `fused`).
function fused_definition(head, body, source)
    names = argument_names(head)
    # A signature that is not understood: the body takes its variables as a
    # closure does.
    names === nothing && return Expr(:block, source, :($fused(() -> $body)))
    # With the line of the definition: the calls in it are found by it.
    raw = written_function(Expr(:tuple, names...), body, keyword_function(head))
    return Expr(:block, source, :($fused($raw, $(names...))))
end

# The variables that the expression `ex` reads and that are not its own, in
# the order it names them: what the function that `@fuse` makes of an
# expression takes as arguments, so that the pass over typed code knows their
# types. Names that are constants of the module `mod` (functions, types,
# modules) are left out, and so is what a function, a macro call or a quote
# inside `ex` names: those the function captures as any closure does. A name
# of a function of the module that `ex` uses as a value, not only to call it,
# is an argument all the same: it may be a variable of the code around the
# macro that has the name of the function, which the macro cannot see, and
# captured, such a variable can be one that Julia keeps in a box.
function free_variables(ex, mod::Module)
    read, bound, values = Symbol[], Symbol[], Symbol[]
    free_variables!(read, bound, ex)
    value_names!(values, ex)
    return filter(unique(read)) do name
        name in bound && return false
        (isdefined(mod, name) && isconst(mod, name)) || return true
        return getglobal(mod, name) isa Function && name in values
    end
end
# The names in `ex` that are not the function of a call or of a broadcast.
function value_names!(values::Vector{Symbol}, ex)
    ex isa Symbol && return push!(values, ex)
    (ex isa Expr && !is_opaque(ex)) || return values
    called = ex.head === :call || (ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple))
    for (i, a) in enumerate(ex.args)
        (called && i == 1 && a isa Symbol) || value_names!(values, a)
    end
    return values
end
function free_variables!(read::Vector{Symbol}, bound::Vector{Symbol}, ex)
    if ex isa Symbol
        # `ccall` is a word of the language, not a function that can be passed.
        (ex in (:_, :end, :begin, :ccall) || Base.isoperator(ex) || isdotted(ex)) || push!(read, ex)
        return nothing
    end
    (ex isa Expr && !is_opaque(ex)) || return nothing
    head, args = ex.head, ex.args
    recurse(x) = free_variables!(read, bound, x)
    if head === :. && length(args) == 2 && args[2] isa QuoteNode
        recurse(args[1])
    elseif head === :kw
        recurse(args[2])
    elseif head === :tuple && any(a -> Meta.isexpr(a, :(=), 2), args)
        # A named tuple: `name = value` in it names a field and binds nothing.
        foreach(a -> recurse(Meta.isexpr(a, :(=), 2) ? a.args[2] : a), args)
    elseif head === :(=) || is_assignment(ex)
        binds!(read, bound, args[1])
        # An updating assignment reads the variable as well.
        head === :(=) || recurse(args[1])
        recurse(args[2])
    elseif head === :local || head === :global
        foreach(a -> binds!(read, bound, a isa Expr && a.head === :(=) ? a.args[1] : a), args)
        foreach(a -> a isa Expr && a.head === :(=) && recurse(a.args[2]), args)
    elseif head === :try
        # try body, the variable of `catch`, its body, and `finally`.
        length(args) >= 2 && args[2] isa Symbol && push!(bound, args[2])
        foreach(i -> i == 2 || recurse(args[i]), eachindex(args))
    else
        foreach(recurse, args)
    end
    return nothing
end
# What the left-hand side `lhs` of an assignment makes a variable of the
# expression, and what it reads.
function binds!(read::Vector{Symbol}, bound::Vector{Symbol}, lhs)
    if lhs isa Symbol
        push!(bound, lhs)
    elseif Meta.isexpr(lhs, :(::), 2)
        binds!(read, bound, lhs.args[1])
        free_variables!(read, bound, lhs.args[2])
    elseif Meta.isexpr(lhs, :tuple) || Meta.isexpr(lhs, :parameters)
        foreach(a -> binds!(read, bound, a), lhs.args)
    else
        # `a[i] = x`, `a.f = x`: nothing is bound.
        free_variables!(read, bound, lhs)
    end
    return nothing
end

# An expression that is not a definition as `@fuse` evaluates it: as the body
# of a function of the variables that it reads, which are passed to it and not
# captured.
function fused_expression(ex, mod::Module, source)
    Meta.isexpr(ex, :block) && return fused_block(ex, mod, source)
    check_expression(ex, Symbol[])
    names = free_variables(ex, mod)
    raw = written_function(Expr(:tuple, names...), Expr(:block, source, ex))
    return :($fused($raw, $(names...)))
end

"""
    @fuse expr

Fuse the elementwise functions in `expr` into the matrix products they are
applied to, and the products into as few launches as possible. `expr` is a
function definition, an assignment, a `begin` block or any other expression, and
means what it means without the macro. Two things change in how it is computed:

- A product `A * B` of [`NPUArray`](@ref) matrices that is an operand of a
  broadcast is not computed on its own. The cores apply the function to each
  tile of the product before they send it.
- The expression (the body, for a function) is one list of stages, which the
  types of its arguments give and which is launched when it ends. Stages that
  fit the cores of one design together run as one launch.

So the expression holds stages, sizes and arithmetic, checks that only throw,
`foldl`, `map` and `foreach` over tuples and calls of other functions under
`@fuse`. Anything else, such as reading a result on the host, is an error
that names the line; the guide lists what that is. On arrays of the host the
expression is plain Julia.

      using NNlib: relu, softmax

      @fuse C .= relu.(A * B .+ bias)

      @fuse function mlp(x, W1, b1, W2, b2, W3, b3)
          h1 = BFloat16.(relu.(W1 * x .+ b1))
          h2 = BFloat16.(relu.(W2 * h1 .+ b2))
          return softmax(W3 * h2 .+ b3; dims = 1)
      end

**What fuses.** A function of the product's elements, of numbers, and of
`NPUArray` vectors with one element per row of the product (a bias). The
vectors have the operands' element type for `BFloat16`, and are `Int32` for
`Int8` operands, whose product is `Int32`; there
`shift_round_saturate.(Int8, ..., shift)` around the expression stores it as
`Int8`. The functions are called with [`Vec`](@ref)s. A number of the type such
vectors carry, and a `Float32` with `BFloat16` operands, is passed when the
product is computed, so a new value runs on the same design. Any other number,
and the shift, is part of the design. A `Float64` is taken as the nearest
`Float32`, so `BFloat16.(A * B .* 0.1)` is computed in `Float32` and not, as by
Julia, in `Float64`; a result of `Float64` is an error. A conversion written in the expression
(`BFloat16.(...)`), or assigning into an array of another element type, narrows
the product in the cores.

**Functions of columns.** `softmax` (with NNlib loaded), [`layernorm`](@ref),
and `sum` and `maximum` with `dims = 1` are functions of whole columns of a
product of `BFloat16` matrices, and are computed in the cores too:

      @fuse p .= softmax(W * h .+ b; dims = 1)

What the function does to single elements comes before its reductions, as in
`softmax(W * h .+ b)`.

**Memory** is allocated as the expression says: a result assigned with `=` or
returned is a new `NPUArray` every time, and `.=` and [`mul!`](@ref) store into
an array that exists, made for example with
`NPUArray{BFloat16}(undef, size(W1, 1), size(x, 2))`.

**Launches do not wait.** The launches are submitted to the task's stream, and
the expression returns before they have finished. Reading a result on the host
waits for the launch that stores it. To time them, use [`IRON.@sync`](@ref), as
in `@elapsed IRON.@sync @fuse C .= relu.(A * B)`: like
[`IRON.synchronize`](@ref) it waits for the launches of the calling task, and
only for those.

**Assignments.** The expression is evaluated in a function of its own. So:

- `@fuse x = expr` assigns `x` where the macro stands, and `@fuse x .= expr`
  stores into the array `x`.
- `@fuse begin ... end` assigns the variables that the statements of the block
  assign.
- An assignment anywhere else in the expression, such as in a branch of an `if`,
  and a `return` are errors when the macro is expanded. This holds for what a
  macro call in the expression expands to as well, as in `@inbounds x = expr`.
"""
macro fuse(ex)
    # An expression that the macro of another module wrote under `@fuse` with
    # `esc` has the names of the code that called that macro: what `@fuse`
    # makes of it is escaped as often.
    escapes = 1
    while Meta.isexpr(ex, :escape, 1)
        ex = ex.args[1]
        escapes += 1
    end
    # What a macro call in the expression assigns or returns is seen as what
    # it expands to. A definition keeps its body as it is written.
    is_definition(ex) || (ex = macroexpand(__module__, ex))
    made = if is_definition(ex)
        Expr(ex.head, ex.args[1], fused_definition(ex.args[1], ex.args[2], __source__))
    elseif Meta.isexpr(ex, :(=), 2)
        Expr(:(=), ex.args[1], fused_expression(ex.args[2], __module__, __source__))
    elseif is_assignment(ex)
        fused_block(Expr(:block, ex), __module__, __source__)
    else
        fused_expression(ex, __module__, __source__)
    end
    for _ in 1:escapes
        made = Expr(:escape, made)
    end
    return made
end
