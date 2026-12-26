# The world age that the compilers run in.
#
# A method that is defined in a session ends the compiled code of every
# function whose inferred code could have called it: a `show` method for a type
# does that to all code that prints a value of unknown type, an interpreter of
# another package to Julia's inference as it is compiled for the interpreters
# here. The code is then compiled again at its next call, which takes a first
# kernel or fused function many times as long. Code that runs in an earlier
# world age keeps the compiled code of that world. So the compilers run in the
# world age in which this package was loaded, the frozen world, and what they
# are given is looked up in the latest one.
#
#     invoke_compiler(f, args...)    f(args...) in the frozen world
#     extended(f, args...)           f(args...) in the latest world, from there
#
# What runs in the frozen world sees no method that was defined after it. The
# code that the compilers compile is not concerned: its methods are looked up by
# inference in the world age that an interpreter is made with, which is the
# latest, overlays included. But the compilers must not themselves call a
# function that a package loaded later, or a user, adds methods to, or a
# function with a value or type of such a package, other than with `extended`:
# they would get the method that was there before, or none. Closures made in the
# frozen world are called in the world of their caller, as any function is, but
# an opaque closure runs in the world it was made in, and so is made with
# `extended` too.

"""
    FrozenWorld()

A world age to run a compiler in: 0 until [`freeze!`](@ref) sets it. The
type follows `FrozenWorld` of GPUCompiler.
"""
mutable struct FrozenWorld
    @atomic world::UInt
    FrozenWorld() = new(0)
end

"""
    freeze!(w::FrozenWorld) -> w

Set `w` to the latest world age.
"""
function freeze!(w::FrozenWorld)
    @atomic :release w.world = Base.get_world_counter()
    return w
end

# The world of the compilers of this package: set when it is loaded (`__init__`),
# and not while it is precompiled.
const COMPILER_WORLD = FrozenWorld()
# Whether the compilers run in `COMPILER_WORLD` (see `unfreeze_compiler!`).
const COMPILER_FROZEN = Threads.Atomic{Bool}(true)

"""
    IRON.unfreeze_compiler!()

Run the compilers of this package in the world age of their caller from now
on, and no longer in the one that the package was loaded in. That is for
working on IRON with Revise: the compilers otherwise run as they were when the
package was loaded, and a change to them shows only in a new session.

```julia
using Revise, IRON
IRON.unfreeze_compiler!()
```

What was compiled before a change is kept: kernels, fused functions, plans
and designs (see [`empty_plans!`](@ref)). Without the frozen world a
first compilation takes longer in a session in which a package that was loaded
after IRON has ended compiled code of the compilers.
[`IRON.freeze_compiler!`](@ref freeze_compiler!) is the reverse.
"""
function unfreeze_compiler!()
    COMPILER_FROZEN[] = false
    return nothing
end

"""
    IRON.freeze_compiler!()

Run the compilers of this package in the world age of now: as they are with
every method that is defined at this point. See
[`IRON.unfreeze_compiler!`](@ref unfreeze_compiler!).
"""
function freeze_compiler!()
    freeze!(COMPILER_WORLD)
    COMPILER_FROZEN[] = true
    return nothing
end

"""
    invoke_compiler(f, args...; kwargs...)

Call `f(args...; kwargs...)` in the frozen world of the compilers, or in the
world of the caller while there is none (see [`unfreeze_compiler!`](@ref)).
`f` is a function of this package, or a closure made in one.

The call is dynamic also when nothing is frozen, so that the code of the
caller does not depend on the compiler and is not compiled again with it. Its
result is not inferred: assert its type.
"""
function invoke_compiler(f, args...; kwargs...)
    world = @atomic :acquire COMPILER_WORLD.world
    (world == 0 || !COMPILER_FROZEN[]) && (world = Base.tls_world_age())
    return Base.invoke_in_world(world, f, args...; kwargs...)
end

"""
    extended(f, args...; kwargs...)

Call `f(args...; kwargs...)` in the latest world age, from a compiler that
runs in the frozen one: for a function that packages and users add methods to
(`IRON.fuses`, `IRON.mlir_eltype`), and for a function of Base that is called
with a value or type of theirs. The result is not inferred: assert its type.
"""
extended(f, args...; kwargs...) = Base.invokelatest(f, args...; kwargs...)
