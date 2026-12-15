# What a core runs in a convolution design (see `conv_program`): the convolution of
# the images it holds, with the fused function and the pooling, and the copies
# between its buffers and the objects of its FIFOs.

"""
    ConvKernel{G,D,KS,C,F,O}()

The convolution a core computes in one go: of `G` images of size `D`
(`(W, H, Cin)`) with `C` kernels of size `KS` (`(KW, KH)`), followed by the
function `F()` (a [`Hole`](@ref) for an [`Epilogue`](@ref), which may pool, or
`Nothing`), stored with
element type `O`.

The images are in a buffer of the core's, one after another as they are in the
host's array, and the results are written to another the same way. The weights
are an object of `16 x columns` `BFloat16`: for every 16 output channels, a
column per kernel element, in the order the core reads the image in (`KW`
fastest, then `KH`, then the input channels), followed by a column per argument
of the function (see [`pack_conv_weights!`](@ref)). The lanes of a vector are 16
output channels: the core multiplies a column of weights with one element of an
image at a time, for all positions of a pooling window at once, applies the
function to the sums, takes the largest over the window, and stores the first
`C` lanes one by one where the channels go.
"""
struct ConvKernel{G, D, KS, C, F, O} end

# The sizes that go with a kernel's parameters.
function conv_geometry(D, KS, C, F)
    W, H, Cin = D
    KW, KH = KS
    Q = nargs(F)
    P = pool_window(epilogue(F))
    OW, OH = W - KW + 1, H - KH + 1
    PW, PH = OW ÷ P, OH ÷ P
    # With up to 8 channels and windows of 2 x 2, a vector holds the channels of
    # the window's two positions in a row, one in each half.
    S = C <= 8 && P == 2 ? 2 : 1
    return (;
        W, H, Cin, KW, KH, Q, P, PW, PH, S, K = KW * KH * Cin,
        input = W * H * Cin, output = PW * PH * C, blocks = cld(C, 16),
    )
end
conv_geometry(::ConvKernel{G, D, KS, C, F}) where {G, D, KS, C, F} = conv_geometry(D, KS, C, F)

"""
    weight_columns(kernel) -> Int

The columns of 16 `BFloat16` that the weights and arguments of a
[`ConvKernel`](@ref) take.
"""
function weight_columns(kernel::ConvKernel)
    g = conv_geometry(kernel)
    return g.blocks * (g.K + g.Q)
end

"""
    fused_value(V, f, wt, column, Val(S), sums...) -> V

What the function `f` of a convolution (a [`Hole`](@ref), or `nothing`) gives
for 16 output channels at one position of the result, as a `V`: `sums` are the
convolution at the positions of the function's pooling window, each a vector of
16 lanes of `Float32`, and argument `q` of the function is column `column + q`
of the weights `wt`. The function of each sum is computed, then the largest
over the window, and then what the function does with that. With `S = 2` a
vector holds two positions of the window, 8 channels in each half.
"""
@intrinsic fused_value(::Type{V}, f, wt::Tile, column::Int, s::Val, sums::Vec...)::V where {V}

function emit_intrinsic!(kc::KernelContext, block::IR.Block, T, ::typeof(fused_value), ops)
    f, S = epilogue(ops[2]), unval(ops[5])
    return emit_code!(kc, block, ops[[3; 4; 6:end]]) do b, wt, column, sums...
        f === nothing && return first(sums)
        loaded = Dict{Int, Any}()
        argument(q, X) = get!(loaded, q) do
            load!(b, Vec{16, BFloat16}, wt, literal(1), call!(b, Base.add_int, Int, column, literal(q)))
        end
        values = Dict{Any, Any}()
        pools = poolings(f)
        if !isempty(pools)
            pool = only(pools)
            x = RegionIR.operand(f.ir, pool, :x)
            each = [value!(b, f, x, Dict{Any, Any}(f.product => sum), argument) for sum in sums]
            largest = first(each)
            for value in each[2:end]
                largest = apply!(b, max, largest, value)
            end
            if S == 2
                halves = call!(b, vwindow, code_type(b.ir, largest), largest, largest, literal(8))
                largest = apply!(b, max, largest, halves)
            end
            values[RegionIR.result(f.ir, pool)] = largest
        end
        values[f.product] = first(sums)
        value!(b, f, f.result, values, argument)
    end
end

# The channels `16 cb + 1` to `16 cb + NCO` of one image, whose elements are in
# `xb`, each in all 16 lanes of a column: the channels' results start after
# element `yb` of `yout`, and their weights after column `wc` of `wt`.
#
# For a pooled position, a core keeps the sums of the `P x P` positions of its
# window in as many accumulators. Along a row of a kernel it loads the `KW`
# columns of weights once and the `KW + P - 1` elements of the image that the
# window's positions in a row of it need, and adds each product of the two into
# the sums it belongs to. Where a vector holds two positions in a row (`S = 2`),
# its halves are 8 channels at neighboring positions, a column of `xb` holds two
# neighboring elements, and an accumulator two positions of the window.
@generated function conv_channels!(
        xb::Tile{BFloat16, Tuple{16, XB}}, wt::Tile{BFloat16, Tuple{16, WC}},
        yout::Tile{O, Tuple{YS}}, tmp::Tile{O, Tuple{16}}, yb::Int, wc::Int,
        ::Val{NCO}, ::ConvKernel{G, D, KS, C, F, O},
    ) where {XB, WC, YS, O, NCO, G, D, KS, C, F}
    g = conv_geometry(D, KS, C, F)
    V = Vec{16, Float32}
    P, KW, S = g.P, g.KW, g.S
    # Accumulator `(d, dy)` holds positions `S d` to `S d + S - 1` of row `dy`
    # of the window.
    acc = [Symbol(:acc, d, :_, dy) for d in 0:(P ÷ S - 1), dy in 0:(P - 1)]
    weights = [Symbol(:weights, kw) for kw in 0:(KW - 1)]
    element = [Symbol(:element, j) for j in 0:(KW + P - S - 1)]
    rows = map(0:(P - 1)) do dy
        quote
            first = (ci * $(g.H) + ph * $P + $dy + kh) * $(g.W) + pw * $P
            $((:($(element[j + 1]) = $V(vload(Vec{16, BFloat16}, xb, 1, first + $(j + 1)))) for j in eachindex(element) .- 1)...)
            $((:($(acc[d + 1, dy + 1]) = muladd($(weights[kw + 1]), $(element[kw + S * d + 1]), $(acc[d + 1, dy + 1]))) for kw in 0:(KW - 1) for d in 0:(P ÷ S - 1))...)
        end
    end
    f = F === Nothing ? nothing : F()
    R = Vec{16, result_eltype(epilogue(F), Float32)}
    body = quote
        for ph in 0:$(g.PH - 1), pw in 0:$(g.PW - 1)
            $((:($a = zero($V)) for a in acc)...)
            for ci in 0:$(g.Cin - 1), kh in 0:$(g.KH - 1)
                column = wc + (ci * $(g.KH) + kh) * $KW
                $((:($(weights[kw + 1]) = $V(vload(Vec{16, BFloat16}, wt, 1, column + $(kw + 1)))) for kw in 0:(KW - 1))...)
                $(rows...)
            end
            result = fused_value($R, $f, wt, wc + $(g.K), Val($S), $(acc...))
            vstore!(convert_elements($O, result), tmp, 1)
            at = yb + ph * $(g.PW) + pw
            for co in 0:$(NCO - 1)
                yout[at + co * $(g.PW * g.PH) + 1] = tmp[co + 1]
            end
        end
        return nothing
    end
    return Expr(:block, Expr(:meta, :inline), body.args...)
end

# Put each of the `E` elements of `xin` from `offset + 1` on in all 16 lanes of a
# column of `xb`, or with `S = 2` in its first 8 lanes and the element after it
# in the other 8.
@inline function broadcast_elements!(
        xb::Tile{BFloat16, Tuple{16, XB}}, xin::Tile{BFloat16, Tuple{XS}}, offset::Int, ::Val{E}, ::Val{1},
    ) where {XB, XS, E}
    for i in 1:E
        vstore!(Vec{16, BFloat16}(xin[offset + i]), xb, 1, i)
    end
    return nothing
end
@inline function broadcast_elements!(
        xb::Tile{BFloat16, Tuple{16, XB}}, xin::Tile{BFloat16, Tuple{XS}}, offset::Int, ::Val{E}, ::Val{2},
    ) where {XB, XS, E}
    # The unit moves lanes of whole registers: the elements are paired as
    # `Float32`, which holds them exactly.
    V = Vec{16, BFloat16}
    wide(x) = Vec{16, Float32}(V(x))
    for i in 1:(E - 1)
        vstore!(V(vwindow(wide(xin[offset + i]), wide(xin[offset + i + 1]), 8)), xb, 1, i)
    end
    vstore!(V(xin[offset + E]), xb, 1, E)
    return nothing
end

"""
    conv_images!(xin, wt, yout, tmp, xb, kernel::ConvKernel)

Compute the convolution `kernel` of the images in `xin` with the weights `wt`
into `yout`. `xb` holds an image with each element in 16 lanes, and `tmp` the 16
lanes of a result on their way to `yout`.
"""
@generated function conv_images!(
        xin::Tile{BFloat16, Tuple{XS}}, wt::Tile{BFloat16, Tuple{16, WC}},
        yout::Tile{O, Tuple{YS}}, tmp::Tile{O, Tuple{16}}, xb::Tile{BFloat16, Tuple{16, XB}},
        kernel::ConvKernel{G, D, KS, C, F, O},
    ) where {XS, WC, YS, O, XB, G, D, KS, C, F}
    g = conv_geometry(D, KS, C, F)
    (G * g.input <= XS && g.input <= XB && G * g.output <= YS && g.blocks * (g.K + g.Q) <= WC) || error(
        "IRON: $G images of $(g.input) elements, their $(g.output) results each and \
        $(g.blocks * (g.K + g.Q)) columns of weights do not fit buffers of $XS, $XB \
        and $YS elements and $WC columns"
    )
    whole, rest = C ÷ 16, C % 16
    plane = g.PW * g.PH
    columns = g.K + g.Q
    # Blocks of 16 channels, and the channels after the last whole one.
    blocks = Any[]
    if whole > 0
        push!(
            blocks, quote
                for cb in 0:$(whole - 1)
                    conv_channels!(
                        xb, wt, yout, tmp, yb + cb * $(16 * plane), cb * $columns,
                        Val(16), kernel,
                    )
                end
            end
        )
    end
    if rest > 0
        push!(
            blocks, :(
                conv_channels!(
                    xb, wt, yout, tmp, yb + $(16 * whole * plane), $(whole * columns),
                    Val($rest), kernel,
                )
            )
        )
    end
    body = quote
        for image in 0:$(G - 1)
            broadcast_elements!(xb, xin, image * $(g.input), Val($(g.input)), Val($(g.S)))
            yb = image * $(g.output)
            $(blocks...)
        end
        return nothing
    end
    return Expr(:block, Expr(:meta, :inline), body.args...)
end

# The lanes of the vectors an object of `X` elements of `T` is copied with: a
# register's worth if the objects are whole registers, half of one if they are
# whole halves, and 1, element by element, otherwise.
function copy_lanes(::Type{T}, X::Integer) where {T}
    for L in (64 ÷ sizeof(T), 32 ÷ sizeof(T))
        (L >= 16 && X % L == 0) && return L
    end
    return 1
end

# Copy the object `obj` to the elements of `buf` from `offset + 1` on, or with
# `Back` those elements of `buf` to `obj`. `offset` is a multiple of the object's
# length, so a vector that starts on one in `obj` does in `buf`.
@generated function copy_object!(
        buf::Tile{T, Tuple{S}}, offset::Int, obj::Tile{T, Tuple{X}}, ::Val{Back},
    ) where {T, S, X, Back}
    L = copy_lanes(T, X)
    move = if L == 1
        Back ? :(obj[i] = buf[offset + i]) : :(buf[offset + i] = obj[i])
    else
        Back ? :(vstore!(vload(Vec{$L, $T}, buf, offset + i), obj, i)) :
            :(vstore!(vload(Vec{$L, $T}, obj, i), buf, offset + i))
    end
    body = quote
        for i in 1:$L:$X
            $move
        end
        return nothing
    end
    return Expr(:block, Expr(:meta, :inline), body.args...)
end

"""
    ConvCoreStage{NX,NY,Kernel}()

What a core does for one convolution of a design (see [`conv_program`](@ref)):
the first object of the convolution on its FIFO of images is a header, whose
first element holds the number of rounds as a `UInt16`. The core takes the
weights off its FIFO of weights and holds them, and for every round takes the
images of `Kernel` (a [`ConvKernel`](@ref) type) off its FIFO of images, `NX`
objects, into its buffer, computes their convolution into its other buffer and
sends that, `NY` objects. With no rounds it has no images of this convolution.
So every core of the design runs the same program, whatever the batch.
"""
struct ConvCoreStage{NX, NY, Kernel} end

function conv_stage_code(::Type{ConvCoreStage{NX, NY, Kernel}}, X, Y) where {NX, NY, Kernel}
    return quote
        rounds = Int32(reinterpret(UInt16, acquire!(x)[1]))
        release!(x)
        wt = acquire!(w)
        for _ in $(Int32(1)):rounds
            for k in 0:$(NX - 1)
                copy_object!(xin, k * $X, acquire!(x), Val(false))
                release!(x)
            end
            conv_images!(xin, wt, yout, tmp, xb, $(Kernel)())
            for k in 0:$(NY - 1)
                copy_object!(yout, k * $Y, acquire!(y), Val(true))
                release!(y)
            end
        end
        release!(w)
    end
end

# The program of a core in a convolution design: its stages one after the other.
conv_core(x, w, y, xin, yout, tmp, xb, stages::Tuple) = run_conv_stages!(x, w, y, xin, yout, tmp, xb, stages)

@generated function run_conv_stages!(
        x::FifoHandle{NX, PX, Tile{BFloat16, Tuple{X}}}, w, y::FifoHandle{NY, PY, Tile{O, Tuple{Y}}},
        xin, yout, tmp, xb, ::Stages,
    ) where {NX, PX, X, NY, PY, O, Y, Stages <: Tuple}
    code = Any[conv_stage_code(S, X, Y) for S in Stages.parameters]
    return Expr(:block, Expr(:meta, :inline), code..., :(return nothing))
end
