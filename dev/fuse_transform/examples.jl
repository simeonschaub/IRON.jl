# The fused functions of the examples through the pass over typed code, with
# arrays of the examples' sizes and no device: each function's stages, or the
# error the pass gives.
#
#     julia --project=examples dev/fuse_transform/examples.jl
using IRON, NNlib, BFloat16s, Microfloats, LinearAlgebra, Printf
const EXAMPLES = joinpath(dirname(dirname(@__DIR__)), "examples")
include(joinpath(EXAMPLES, "mnist.jl"))
module Transformer
    include(joinpath(Main.EXAMPLES, "transformer.jl"))
end

array(T, dims...) = NPUArray{T, length(dims)}(nothing, zeros(T, dims...))
const B = BFloat16

function through_pass(name, f, args...)
    println("=== ", name)
    flush(stdout)
    Base.ScopedValues.with(IRON.ON_TILES => true, IRON.FUSE_PASS => true) do
        try
            code = IRON.fused_code(f, args...)
            foreach(stage -> println("  ", stage), code.stages)
        catch err
            err isa IRON.ProgramError || rethrow()
            println("  ", sprint(showerror, err))
        end
    end
    return nothing
end

N = 64
mlp = (
    W1 = array(B, 512, 784), b1 = array(B, 512), W2 = array(B, 512, 512), b2 = array(B, 512),
    W3 = array(B, 10, 512), b3 = array(B, 10),
)
a = (h1 = array(B, 512, N), h2 = array(B, 512, N), p = array(Float32, 10, N))
through_pass("mlp!", mlp!, a, array(B, 784, N), mlp, B, 1.0f0)

lenet = (
    w1 = array(B, 5, 5, 1, 6), b1 = array(B, 1, 1, 6), w2 = array(B, 5, 5, 6, 16), b2 = array(B, 1, 1, 16),
    W3 = array(B, 120, 256), b3 = array(B, 120), W4 = array(B, 84, 120), b4 = array(B, 84),
    W5 = array(B, 10, 84), b5 = array(B, 10),
)
a = (
    h1 = array(B, 12, 12, 6, N), h2 = array(B, 4, 4, 16, N), h3 = array(B, 120, N), h4 = array(B, 84, N),
    p = array(Float32, 10, N),
)
x = array(B, 28, 28, 1, N)
through_pass("lenet!", lenet!, a, x, lenet, B, 1.0f0)
through_pass("lenet_convolutions!", lenet_convolutions!, a, x, lenet)
through_pass("lenet_dense!", lenet_dense!, a, lenet)

a = (h1 = array(Int8, 512, N), h2 = array(Int8, 512, N), p = array(Int8, 10, N))
through_pass(
    "qmlp!", qmlp!, a, array(Int8, 784, N), array(Int8, 512, 784), array(Int32, 512), array(Int8, 512, 512),
    array(Int32, 512), array(Int8, 10, 512), array(Int32, 10), (7, 7, 7),
)

# The transformer, a token at a time and a text at a time.
let T = Transformer
    (; d, heads, hidden, context) = T.GPT
    for N in (16, 128)
        a = (
            z = array(B, d, N), q = array(B, heads * d, N), k = array(B, d, N), v = array(B, heads * d, N),
            p = array(B, context, heads * N), x = array(B, d, N), h = array(B, hidden, N), t = array(B, d, N),
            out = array(B, d, N),
        )
        unit = array(B, d, d)
        w = (;
            Wq = array(B, heads * d, d), bq = array(B, heads * d), Wk = array(B, d, d), Wvo = array(B, heads * d, d),
            bo = array(B, d), W1 = array(B, hidden, d), c1 = array(B, hidden), W2 = array(B, d, hidden),
            c2 = array(B, d), u1 = 0.5f0, unit2 = unit, key_scale = 1.0f0, value_scale = 1.0f0, plain = true,
        )
        cache = (; keys = array(B, context, d), values = array(B, d, heads * context))
        mask = array(B, context, heads * N)
        x = array(B, d, N)
        through_pass("project! with $N columns", T.project!, a, x, w, unit, B)
        through_pass("attend! with $N columns", T.attend!, a, x, cache, mask, w, unit, B)
        through_pass("attend_stored! with $N columns", T.attend_stored!, a, x, cache, mask, w, unit, B)
        vocabulary = 65
        bucket = (; x, blocks = [a, a], z = array(B, d, N), logits = array(Float32, vocabulary, N), mask)
        weights = (; blocks = [w, w], Wout = array(B, vocabulary, d), bout = array(B, vocabulary))
        through_pass("head! with $N columns", T.head!, bucket, x, weights, unit, B)
        N == 16 || continue
        net = T.Network{typeof(unit)}(
            nothing, weights, (; tok = zeros(Float32, d, vocabulary), pos = zeros(Float32, d, context)), unit,
            Any[cache, cache], Dict{Int, Any}(N => bucket), mask, B, 1.0f0, 0,
        )
        through_pass("blocks!", T.blocks!, net, bucket, mask, 1, 1)
    end
end

# The transformer for several texts at once, with `d` of 256.
let T = Transformer
    d, hidden, N, vocabulary = 256, 1024, 64, 65
    parts = N * (d ÷ T.NORM_ROWS)
    s = (;
        z = array(B, T.NORM_ROWS, parts), qkv = array(B, 3d, N), att = array(B, d, N), x = array(B, d, N),
        h = array(B, hidden, N), out = array(B, d, N),
    )
    units = (; d = array(B, d, d), norm = array(B, T.NORM_ROWS, T.NORM_ROWS))
    w = (;
        Wqkv = array(B, 3d, d), bqkv = array(B, 3d), Wo = array(B, d, d), bo = array(B, d), W1 = array(B, hidden, d),
        c1 = array(B, hidden), W2 = array(B, d, hidden), c2 = array(B, d),
    )
    x = array(B, d, N)
    through_pass("batch_project!", T.batch_project!, s, x, w, units, B)
    through_pass("batch_mix!", T.batch_mix!, s, x, w, units, B)
    a = (; x, blocks = [s, s], z = array(B, T.NORM_ROWS, parts), logits = array(Float32, vocabulary, N))
    weights = (; blocks = [w, w], Wout = array(B, vocabulary, d), bout = array(B, vocabulary))
    through_pass("batch_head!", T.batch_head!, a, x, weights, units, B)
end
