# Tests for kernels that compute with vectors: integer and unsigned lanes,
# windows, accesses that stay in the tile, and products. Some of them build a
# design with the tools; none needs an NPU.

@isdefined(IRON_TEST_SETUP) || include("setup.jl")

function max_window!(a::Tile{Int32, Tuple{64}}, o::Tile{Int32, Tuple{64}})
    V = Vec{16, Int32}
    w = vwindow(vload(V, a, 1), vload(V, a, 17), 3)
    vstore!(max(vload(V, a, 33), w), o, 1)
    return nothing
end

product_of_strips!(a, b, c) = (IRON.NPUTile.mac_strips!(c, a, b); nothing)

# The operations whose signed and unsigned forms differ, on unsigned lanes.
function unsigned_lanes!(a::Tile{T, Tuple{128}}, o::Tile{T, Tuple{128}}) where {T}
    V = Vec{64 ÷ sizeof(T), T}
    x, y = vload(V, a, 1), vload(V, a, 65)
    vstore!(max(x, y), o, 1)
    vstore!(vselect(vlt(x, y), min(x, y), x - y), o, 65)
    o[128] = maximum(x)
    return nothing
end

function unsigned_scalars!(a::Tile{UInt32, Tuple{4}}, o::Tile{Float32, Tuple{4}})
    x, y = a[1], a[2]
    a[3] = x < y ? div(x, y) : rem(x, y)
    o[1] = Float32(x)
    a[4] = unsafe_trunc(UInt32, o[2])
    return nothing
end

function narrows_unsigned!(a::Tile{UInt32, Tuple{64}}, o::Tile{UInt8, Tuple{64}})
    vstore!(vsrs(Vec{64, UInt8}, vload(Vec{64, UInt32}, a, 1), Int32(2)), o, 1)
    return nothing
end

function narrows!(a::Tile{Int32, Tuple{64}}, o::Tile{Int8, Tuple{64}})
    vstore!(vsrs(Vec{64, Int8}, vload(Vec{64, Int32}, a, 1), Int32(2)), o, 1)
    return nothing
end

# Copies the first half of a tile, by vectors and by elements, and fills the other.
function copies_and_fills!(a::Tile{Int32, Tuple{1024}}, o::Tile{Int32, Tuple{1024}})
    for i in 0:15
        vstore!(vload(Vec{16, Int32}, a, 16 * i + 1), o, 16 * i + 1)
    end
    for i in 257:512
        o[i] = a[i]
    end
    for i in 32:63
        vstore!(zero(Vec{16, Int32}), o, 16 * i + 1)
    end
    return nothing
end

function window_too_far!(a::Tile{Int32, Tuple{64}})
    V = Vec{16, Int32}
    vstore!(vwindow(vload(V, a, 1), vload(V, a, 17), 17), a, 33)
    return nothing
end

# One vector past the end of a 16-element tile, which would overwrite the buffer
# after it.
function stores_past_end!(a::Tile{Int32, Tuple{16}}, b::Tile{Int32, Tuple{16}})
    vstore!(vload(Vec{16, Int32}, a, 1), b, 17)
    return nothing
end

# Reads the last 16 of a 4 x 8 tile, from column 3 on.
function loads_last_columns!(a::Tile{Int32, Tuple{4, 8}}, b::Tile{Int32, Tuple{16}})
    vstore!(vload(Vec{16, Int32}, a, 1, 5), b, 1)
    return nothing
end

function loads_from_column_zero!(a::Tile{Int32, Tuple{4, 8}}, b::Tile{Int32, Tuple{16}})
    vstore!(vload(Vec{16, Int32}, a, 1, 0), b, 1)
    return nothing
end

# One output column per vector: read the matching column of `a`, broadcast an
# element of `b`, multiply-accumulate. This is the column-major mirror of the shape
# aie::mmul has -- a tile is column-major, so the contiguous `vector.load` runs down
# a column of `a`, and the accumulator carries a whole column of `c`.
#
# The operands are widened as vectors, never as scalars: both MAC patterns require
# "widening ops in the lhs and rhs operands", so a scalar widened before the
# broadcast leaves the multiply in the accumulator's type, which no hardware
# multiplier has. `Vec{N,T}(::Vec{N,T})` emits nothing, so one kernel covers the
# same-type case too.
mac_via(::Type{T}, ::Type{Tacc}) where {T, Tacc} = Tacc
mac_via(::Type{Float8_E4M3FN}, ::Type{Float32}) = BFloat16

function matmul_vec!(
        a::Tile{T, Tuple{M, K}}, b::Tile{T, Tuple{K, N}}, c::Tile{Tacc, Tuple{M, N}}
    ) where {T, Tacc, M, K, N}
    Mid = mac_via(T, Tacc)
    for j in 1:N
        acc = zero(Vec{M, Tacc})
        for k in 1:K
            av = vload(Vec{M, T}, a, 1, k)
            bv = Vec{M, T}(b[k, j])
            acc = muladd(Vec{M, Tacc}(Vec{M, Mid}(av)), Vec{M, Tacc}(Vec{M, Mid}(bv)), acc)
        end
        vstore!(acc, c, 1, j)
    end
    return nothing
end

@testset "integer vector operations" begin
    A16, A8, A32 = Tile{Int16, Tuple{64}}, Tile{Int8, Tuple{64}}, Tile{Int32, Tuple{64}}
    ir = lower(Tuple{A16, A16}) do a, o
        x = vload(Vec{32, Int16}, a, 1)
        y = xor(x << 3 & Vec{32, Int16}(0x70), x) | Vec{32, Int16}(1)
        vstore!(vselect(IRON.vlt(x, y), x, vselect(IRON.veq(x, y), y, x)), o, 1)
    end
    for op in ("shli", "andi", "xori", "ori", "cmpi", "select")
        @test occursin(Regex("arith\\.$op .*vector<32xi16>"), ir)
    end
    # Unsigned lanes take the unsigned maximum and comparison.
    U16 = Tile{UInt16, Tuple{64}}
    ir = lower(Tuple{U16, U16}) do a, o
        x = vload(Vec{32, UInt16}, a, 1)
        vstore!(vselect(IRON.vlt(x, Vec{32, UInt16}(9)), x, max(x, Vec{32, UInt16}(40000))), o, 1)
    end
    @test occursin("arith.maxui", ir) && occursin("arith.cmpi ult", ir)

    # The vector unit has these for some lane widths and counts only, and the
    # others are named when the kernel is compiled.
    @test_throws "`<<` does not compile for Vec{16, Int16}" lower(
        (a, o) -> vstore!(vload(Vec{16, Int16}, a, 1) << 2, o, 1), Tuple{A16, A16}
    )
    @test_throws "`<<` does not compile for Vec{32, Int8}" lower(
        (a, o) -> vstore!(vload(Vec{32, Int8}, a, 1) << 2, o, 1), Tuple{A8, A8}
    )
    @test_throws "`&` does not compile for Vec{16, Int8}" lower(
        (a, o) -> vstore!(vload(Vec{16, Int8}, a, 1) & Vec{16, Int8}(3), o, 1), Tuple{A8, A8}
    )
    @test_throws "`vlt` does not compile for Vec{32, Int32}" lower(Tuple{A32, A32}) do a, o
        x = vload(Vec{32, Int32}, a, 1)
        vstore!(vselect(IRON.vlt(x, Vec{32, Int32}(3)), x, Vec{32, Int32}(3)), o, 1)
    end
    @test_throws "`veq` does not compile for Vec{64, Int8}" lower(Tuple{A8, A8}) do a, o
        x = vload(Vec{64, Int8}, a, 1)
        vstore!(vselect(IRON.veq(x, Vec{64, Int8}(3)), x, Vec{64, Int8}(0)), o, 1)
    end
    U8 = Tile{UInt8, Tuple{64}}
    @test_throws "`vlt` does not compile for Vec{64, Int8}" lower(Tuple{A8, A8}) do a, o
        x = vload(Vec{64, Int8}, a, 1)
        vstore!(vselect(IRON.vlt(x, Vec{64, Int8}(3)), Vec{64, Int8}(1), x), o, 1)
    end
    @test_throws "`/` does not compile for Vec{16, Int32}" lower(Tuple{A32, A32}) do a, o
        vstore!(vload(Vec{16, Int32}, a, 1) / Vec{16, Int32}(3), o, 1)
    end
    # Of floats, BFloat16 lanes compare, and Float32 lanes do not select.
    B16, F32 = Tile{BFloat16, Tuple{64}}, Tile{Float32, Tuple{32}}
    ir = lower(Tuple{B16, B16}) do a, o
        x, y = vload(Vec{32, BFloat16}, a, 1), vload(Vec{32, BFloat16}, a, 33)
        vstore!(vselect(IRON.vlt(x, y), x, vselect(IRON.veq(x, y), y, x)), o, 1)
    end
    @test occursin(r"arith\.cmpf olt, .*vector<32xbf16>", ir) && occursin("arith.cmpf oeq", ir)
    @test_throws "`vlt` does not compile for Vec{16, Float32}" lower(Tuple{F32, F32}) do a, o
        x, y = vload(Vec{16, Float32}, a, 1), vload(Vec{16, Float32}, a, 17)
        vstore!(vreinterpret(Vec{16, Float32}, vselect(IRON.vlt(x, y), vreinterpret(Vec{16, Int32}, x), vreinterpret(Vec{16, Int32}, y))), o, 1)
    end
    @test_throws "`vselect` does not compile for Vec{16, Float32}" lower(Tuple{F32, F32}) do a, o
        x, y = vload(Vec{16, Float32}, a, 1), vload(Vec{16, Float32}, a, 17)
        bits = vreinterpret(Vec{16, Int32}, x)
        vstore!(vselect(IRON.vlt(bits, vreinterpret(Vec{16, Int32}, y)), x, y), o, 1)
    end
    @test_throws "`max` and `min` do not compile for Vec{64, UInt8}" lower(
        (a, o) -> vstore!(max(vload(Vec{64, UInt8}, a, 1), Vec{64, UInt8}(3)), o, 1), Tuple{U8, U8}
    )
    @test_throws "`max` and `min` do not compile for Vec{64, UInt16}" lower(
        (a, o) -> vstore!(min(vload(Vec{64, UInt16}, a, 1), Vec{64, UInt16}(3)), o, 1), Tuple{U16, U16}
    )
    @test_throws "`vlt` does not compile for Vec{64, UInt16}" lower(Tuple{U16, U16}) do a, o
        x = vload(Vec{64, UInt16}, a, 1)
        vstore!(vselect(IRON.vlt(x, Vec{64, UInt16}(3)), Vec{64, UInt16}(1), x), o, 1)
    end
    # `>>` shifts signed lanes that fill a register, and nothing else.
    for (T, N) in ((Int8, 64), (Int16, 32), (Int32, 16))
        A = Tile{T, Tuple{N}}
        @test occursin(Regex("arith\\.shrsi .*vector<$(N)xi$(8 * sizeof(T))>"), lower(shifts_right!, Tuple{A, A, A}))
    end
    @test_throws "`>>` does not compile for Vec{16, Int16}" lower(
        (a, o) -> vstore!(vload(Vec{16, Int16}, a, 1) >> 2, o, 1), Tuple{A16, A16}
    )
    @test_throws "`>>` does not compile for Vec{64, Int16}" lower(
        (a, o) -> vstore!(vload(Vec{64, Int16}, a, 1) >> 2, o, 1), Tuple{A16, A16}
    )
    @test_throws "`>>` does not compile for Vec{32, UInt16}: the vector unit shifts signed lanes" lower(
        (a, o) -> vstore!(vload(Vec{32, UInt16}, a, 1) >> 2, o, 1), Tuple{U16, U16}
    )
    @test !hasmethod(>>>, Tuple{Vec{32, Int16}, Int})
    # Signed lanes convert to signed ones and unsigned to unsigned, at any number of lanes.
    @test_throws "unsupported vector conversion from Int8 to UInt16" lower(
        (a, o) -> vstore!(Vec{8, UInt16}(vload(Vec{8, Int8}, a, 1)), o, 1), Tuple{A8, U16}
    )
    @test_throws "unsupported vector conversion from Int8 to UInt16" lower(
        (a, o) -> vstore!(Vec{16, UInt16}(vload(Vec{16, Int8}, a, 1)), o, 1), Tuple{A8, U16}
    )
    # A count outside of the width of a lane gives what it gives for an integer. A
    # constant count costs no operation.
    shifted(f) = lower((a, o) -> vstore!(f(vload(Vec{16, Int32}, a, 1), a[1]), o, 1), Tuple{A32, A32})
    ir = shifted((x, n) -> x >> 40)
    @test occursin("arith.shrsi", ir) && occursin("constant 31 : i32", ir) && !occursin("arith.cmpi", ir)
    ir = shifted((x, n) -> x << 40)
    @test !occursin("arith.shli", ir) && !occursin("arith.cmpi", ir)
    ir = shifted((x, n) -> x << -1)
    @test occursin("arith.shrsi", ir) && !occursin("arith.shli", ir) && !occursin("arith.cmpi", ir)
    ir = shifted((x, n) -> x >> -2)
    @test occursin("arith.shli", ir) && !occursin("arith.shrsi", ir) && !occursin("arith.cmpi", ir)
    ir = shifted((x, n) -> x >> 3)
    @test occursin("arith.shrsi", ir) && occursin("constant 3 : i32", ir) && !occursin("arith.cmpi", ir)
    # A count of the data is compared before the shift, outside of the lanes.
    for f in ((x, n) -> x >> n, (x, n) -> x << n)
        ir = shifted(f)
        @test occursin("arith.shrsi", ir) && occursin("arith.shli", ir)
        @test occursin(r"arith\.cmpi[^\n]*: i32", ir) && !occursin(r"arith\.(cmpi|select|minsi|minui)[^\n]*vector", ir)
    end
    # One without a sign shifts one way only, so lanes without a sign shift left by it.
    for (T, N) in ((UInt8, 64), (UInt16, 32), (UInt32, 16))
        A = Tile{T, Tuple{N}}
        ir = lower((a, o) -> vstore!(vload(Vec{length(a), eltype(a)}, a, 1) << a[1], o, 1), Tuple{A, A})
        @test occursin("arith.shli", ir) && !occursin("arith.shr", ir)
    end
    ir = shifted((x, n) -> x >> (n % UInt32))
    @test occursin("arith.shrsi", ir) && !occursin("arith.shli", ir)
    @test_throws "make its count unsigned, as `n % UInt32` does" lower(
        (a, o) -> vstore!(vload(Vec{32, UInt16}, a, 1) << (a[1] % Int32), o, 1), Tuple{U16, U16}
    )
end

@testset "products of tiles in strips of 8 rows" begin
    # The blocks of a strip lie one after another, then those of the next one.
    in_strips(x) = reshape(permutedims(reshape(x, 8, size(x, 1) ÷ 8, size(x, 2)), (1, 3, 2)), size(x))
    # Steps along K without a loop and with one, and a last column of blocks alone.
    for (M, K, N) in ((16, 40, 8), (16, 64, 24), (32, 56, 8))
        a, b = rand(Int8, M, K), rand(Int8, K, N)
        c = rand(Int32(-9):Int32(9), M, N)
        sums = in_strips(c)
        tile(x) = Tile{eltype(x), Tuple{size(x)...}}
        run_kernel(product_of_strips!, Tuple{tile(a), tile(b), tile(c)}, in_strips(a), in_strips(b), sums)
        @test sums == in_strips(c .+ Int32.(a) * Int32.(b))
    end
    A, B, C = Tile{Int8, Tuple{64, 128}}, Tile{Int8, Tuple{128, 64}}, Tile{Int32, Tuple{64, 64}}
    # The address of a block is a step from that of the one before it.
    @test occursin("llvm.getelementptr", lower(product_of_strips!, Tuple{A, B, C}))
end

@testset "vector max and window" begin
    ir = lower(max_window!, Tuple{Tile{Int32, Tuple{64}}, Tile{Int32, Tuple{64}}})
    @test occursin(r"arith\.maxsi .*vector<16xi32>", ir)
    # Three lanes of i32 are twelve bytes.
    @test occursin("arith.constant 12 : i32", ir)
    @test occursin("aievec.shift", ir)
    @test_throws "outside 0:16" lower(window_too_far!, Tuple{Tile{Int32, Tuple{64}}})
end

@testset "lanes of Float16 are moved and not computed" begin
    H, F = Tile{Float16, Tuple{32}}, Tile{Float32, Tuple{32}}
    V = Vec{16, Float16}
    moved = string(lower((a, o) -> vstore!(vload(V, a, 17), o, 1), Tuple{H, H}))
    @test occursin("vector<16xf16>", moved)
    for kernel in (
            (a, o) -> vstore!(vload(V, a, 1) + vload(V, a, 17), o, 1),
            (a, o) -> vstore!(vload(V, a, 1) * vload(V, a, 17), o, 1),
            (a, o) -> vstore!(max(vload(V, a, 1), vload(V, a, 17)), o, 1),
            (a, o) -> vstore!(muladd(vload(V, a, 1), vload(V, a, 17), vload(V, o, 1)), o, 1),
        )
        @test_throws "has none of Float16. Use one of those two types" lower(kernel, Tuple{H, H})
    end
    @test_throws IRON.KernelError lower((a, o) -> vstore!(vload(V, a, 1) + vload(V, a, 17), o, 1), Tuple{H, H})
    # To and from the other floats, and to integers.
    @test_throws "a conversion of lanes does not compile for Vec{16, Float16}" lower(
        (a, o) -> vstore!(Vec{16, Float32}(vload(V, a, 1)), o, 1), Tuple{H, F},
    )
    @test_throws "a conversion of lanes does not compile for Vec{16, Float16}" lower(
        (a, o) -> vstore!(V(vload(Vec{16, Float32}, a, 1)), o, 1), Tuple{F, H},
    )
    @test_throws "a conversion of lanes does not compile for Vec{16, Float16}" lower(
        (a, o) -> vstore!(Vec{16, Int16}(vload(V, a, 1)), o, 1), Tuple{H, Tile{Int16, Tuple{32}}},
    )
end

@testset "vector accesses stay in the tile" begin
    T16 = Tile{Int32, Tuple{16}}
    T48 = Tile{Int32, Tuple{4, 8}}
    @test_throws "covers elements 17 to 32, outside the tile's 16" lower(
        stores_past_end!, Tuple{T16, T16}
    )
    # The error is the kernel's, and says where in it.
    @test_throws IRON.KernelError lower(stores_past_end!, Tuple{T16, T16})
    @test_throws r"outside the tile's 16.* at .*vectors\.jl:\d+" lower(stores_past_end!, Tuple{T16, T16})
    @test occursin("vector.load", lower(loads_last_columns!, Tuple{T48, T16}))
    @test_throws "covers elements -3 to 12" lower(loads_from_column_zero!, Tuple{T48, T16})
end

@testset "unsigned lanes and scalars" begin
    # Integers are signless in MLIR: each operation says how it reads them.
    ir = lower(unsigned_lanes!, Tuple{Tile{UInt16, Tuple{128}}, Tile{UInt16, Tuple{128}}})
    @test occursin(r"arith\.maxui .*vector<32xi16>", ir)
    @test occursin(r"arith\.minui .*vector<32xi16>", ir)
    @test occursin(r"arith\.cmpi ult, .*vector<32xi16>", ir)
    # The vector unit's reduction is signed: unsigned lanes are reduced with
    # their top bits flipped.
    @test occursin(r"arith\.xori .*vector<32xi16>", ir)
    @test occursin(r"vector\.reduction <maxsi>, .*vector<32xi16>", ir)
    @test occursin(r"arith\.xori .*: i16", ir)
    @test !occursin(r"arith\.(maxsi|minsi|divsi)|<maxui>|cmpi slt", ir)
    signed = lower(unsigned_lanes!, Tuple{Tile{Int16, Tuple{128}}, Tile{Int16, Tuple{128}}})
    @test occursin(r"arith\.maxsi .*vector<32xi16>", signed)
    @test occursin(r"vector\.reduction <maxsi>, .*vector<32xi16>", signed)
    @test !occursin("arith.xori", signed)
    @test occursin(r"arith\.cmpi slt, .*vector<32xi16>", signed)
    @test_throws "8-bit lanes compare as signed only" lower(
        unsigned_lanes!, Tuple{Tile{UInt8, Tuple{128}}, Tile{UInt8, Tuple{128}}}
    )
    @test_throws "narrows signed integers" lower(
        narrows_unsigned!, Tuple{Tile{UInt32, Tuple{64}}, Tile{UInt8, Tuple{64}}}
    )
    @test occursin(
        r"\"aievec\.srs\"\(%\w+, %\w+\) \{saturate\}",
        lower(narrows!, Tuple{Tile{Int32, Tuple{64}}, Tile{Int8, Tuple{64}}}),
    )
    # `aiecc` starts a core that narrows by turning saturation on (control
    # register 0) and setting the rounding to nearest with halves upwards
    # (mode 9 in register 1).
    mktempdir() do dir
        A, O = Tile{Int32, Tuple{64}}, Tile{Int8, Tuple{64}}
        fa, fo = ObjectFifo{A}("a"), ObjectFifo{O}("o")
        rt = Runtime()
        start!(rt, Worker(narrows!, [consumer(fa), producer(fo)]))
        fill!(rt, producer(fa), 1)
        drain!(rt, consumer(fo), 2)
        redirect_stdio(; stdout = devnull, stderr = devnull) do
            IRON.compile(Program(npu2, rt, [A, O]); workdir = dir, cache = false)
        end
        core = read(joinpath(dir, only(filter(startswith("peano-compat_"), readdir(dir)))), String)
        @test occursin("@llvm.aie2p.set.ctrl.reg(i32 0, i32 1)", core)
        @test occursin("@llvm.aie2p.set.ctrl.reg(i32 1, i32 9)", core)
    end
    # The loops of a kernel that copy or fill a tile stay loops, whether
    # over vectors or elements: a core's `memcpy` and `memset` are slow.
    mktempdir() do dir
        T = Tile{Int32, Tuple{1024}}
        fa, fo = ObjectFifo{T}("a"), ObjectFifo{T}("o")
        rt = Runtime()
        start!(rt, Worker(copies_and_fills!, [consumer(fa), producer(fo)]))
        fill!(rt, producer(fa), 1)
        drain!(rt, consumer(fo), 2)
        redirect_stdio(; stdout = devnull, stderr = devnull) do
            IRON.compile(Program(npu2, rt, [T, T]); workdir = dir, cache = false)
        end
        cores = filter(f -> startswith(f, "peano-opted_") && endswith(f, ".ll"), readdir(dir))
        @test !isempty(cores)
        @test !any(f -> occursin(r"call .*@(llvm\.)?mem(cpy|set|move)", read(joinpath(dir, f), String)), cores)
        # The check of the lock instructions reads the code that is in the
        # design: `llc` as it runs it makes the object file of `aiecc`.
        peano = IRON.AIE_LLVM_Toolchain_jll.artifact_dir
        for core in cores
            name = first(splitext(chopprefix(core, "peano-opted_")))
            object = joinpath(dir, "again.o")
            run(IRON.llc_command(peano, joinpath(dir, core), object; kind = "obj"))
            @test read(object) == read(joinpath(dir, name, "$name.o"))
            @test occursin(r"\bacq\b", read(joinpath(dir, "peano-opted_$name.s"), String))
        end
        @test IRON.close_locks_message(dir) === nothing
    end
    # A design for an NPU1 builds: its cores are AIE2, whose code the
    # check of the lock instructions does not read.
    mktempdir() do dir
        T = Tile{Int32, Tuple{1024}}
        fa, fo = ObjectFifo{T}("a"), ObjectFifo{T}("o")
        rt = Runtime()
        start!(rt, Worker(copies_and_fills!, [consumer(fa), producer(fo)]))
        fill!(rt, producer(fa), 1)
        drain!(rt, consumer(fo), 2)
        program = Program(IRON.npu1, rt, [T, T])
        @test !occursin("set.ctrl.reg", IRON.generate_mlir(program))
        redirect_stdio(; stdout = devnull, stderr = devnull) do
            IRON.compile(program; workdir = dir, cache = false)
        end
        cores = filter(f -> startswith(f, "peano-opted_") && endswith(f, ".ll"), readdir(dir))
        @test !isempty(cores) && all(f -> IRON.code_architecture(joinpath(dir, f)) == "aie2", cores)
        @test !any(endswith(".s"), readdir(dir))
        @test filesize(joinpath(dir, "design.xclbin")) > 0
        @test IRON.close_locks_message(dir) === nothing
    end
    # That a design has lock instructions that are too close in all of its builds is
    # kept, and it is not built again. `aiecc` would fail with this flag.
    mktempdir() do dir
        T = Tile{Int32, Tuple{1024}}
        fa, fo = ObjectFifo{T}("a"), ObjectFifo{T}("o")
        rt = Runtime()
        start!(rt, Worker(copies_and_fills!, [consumer(fa), producer(fo)]))
        fill!(rt, producer(fa), 1)
        drain!(rt, consumer(fo), 2)
        program, peano, flags = Program(npu2, rt, [T, T]), IRON.AIE_LLVM_Toolchain_jll.artifact_dir, ["--no-such-flag"]
        key = IRON.design_key(IRON.generate_mlir(program), peano, flags)
        IRON.ObjCache.put!(IRON.LOCKS_NAMESPACE, IRON.locks_key(key), Vector{UInt8}("`acq` after `rel`"))
        @test_throws "cycles apart, with which the core can compute wrong values or hang: `acq` after `rel`" IRON.compile(program; workdir = dir, flags)
        @test !isfile(joinpath(dir, "aiecc.log"))
        # The same for an instruction under a wrong mode in all builds.
        other = ["--no-flag-either"]
        key = IRON.design_key(IRON.generate_mlir(program), peano, other)
        IRON.ObjCache.put!(IRON.MODES_NAMESPACE, IRON.modes_key(key), Vector{UInt8}("`vsrs.4x` finds 1"))
        @test_throws "with which the core computes wrong values: `vsrs.4x` finds 1" IRON.compile(program; workdir = dir, flags = other)
        @test !isfile(joinpath(dir, "aiecc.log"))
    end
    # Each of several cores is checked by its own code, though `llc` runs for
    # some of them at the same time.
    mktempdir() do dir
        peano = IRON.AIE_LLVM_Toolchain_jll.artifact_dir
        code(lock, gap) = "target triple = \"aie2p\"\nmodule asm \"rel #$lock, r1\"\n" * "module asm \"nop\"\n"^gap * "module asm \"acq #$lock, r1\"\n"
        message_of() = (IRON.write_assembly(dir, peano); IRON.close_locks_message(dir))
        foreach(i -> write(joinpath(dir, "peano-opted_core$i.ll"), code(40 + i, 5)), 1:9)
        @test message_of() === nothing
        for i in (1, 5, 9)
            write(joinpath(dir, "peano-opted_core$i.ll"), code(40 + i, 1))
            message = message_of()
            @test occursin("`acq #$(40 + i)` can start 2 cycles after `rel #$(40 + i)`", message)
            @test occursin("peano-opted_core$i.s", message)
            write(joinpath(dir, "peano-opted_core$i.ll"), code(40 + i, 5))
        end
        # The cores that the code is for are named, by their own files.
        write(joinpath(dir, "peano-opted_core1.ll"), code(41, 1))
        write(joinpath(dir, "core1.ll"), "; ModuleID = 'shared'\ndefine void @kernel()\n")
        for core in ("main_core_0_2", "main_core_1_2")
            write(joinpath(dir, "$(IRON.CORE_CODE)$core.ll"), "; ModuleID = '$core'\ndefine void @$core()\n")
        end
        write(joinpath(dir, "$(IRON.CORE_CODE)main_core_2_2.ll"), "define i32 @other()\n")
        @test occursin("in core main_core_0_2, main_core_1_2, line", message_of())
        # Code for another architecture is left alone.
        write(joinpath(dir, "peano-opted_core1.ll"), replace(code(41, 1), "\"aie2p\"" => "\"aie2\""))
        @test message_of() === nothing
    end
    scalar = lower(unsigned_scalars!, Tuple{Tile{UInt32, Tuple{4}}, Tile{Float32, Tuple{4}}})
    @test occursin("arith.cmpi ult", scalar)
    @test occursin("arith.divui", scalar) && occursin("arith.remui", scalar)
    @test occursin("arith.uitofp", scalar) && occursin("arith.fptoui", scalar)
    @test !occursin(r"arith\.(divsi|remsi|sitofp|fptosi)|cmpi slt", scalar)
end

@testset "subtracting a widened vector" begin
    # The subtraction takes the widened subtrahend as it is.
    ir = lower(subtracts_widened!, Tuple{Tile{Float32, Tuple{16}}, Tile{BFloat16, Tuple{16}}, Tile{Float32, Tuple{16}}})
    a = match(r"(%\w+) = vector\.load %arg0", ir)[1]
    wide = match(r"(%\w+) = arith\.extf %\w+ : vector<16xbf16> to vector<16xf32>", ir)[1]
    @test occursin("arith.subf $a, $wide : vector<16xf32>", ir)
    @test !occursin("arith.addf", ir)
end

@testset "vector kernels" begin
    # 16 lanes: convert-vector-to-aievec lowers vector.fma only for f32 at 16
    # lanes and bf16 at 16 or 32, matching AIE2's 512-bit vector registers.
    S = Tile{Float32, Tuple{16, 16}}
    ir = lower(matmul_vec!, Tuple{S, S, S})

    # The vector dialect is what convert-vector-to-aievec ingests; these four
    # ops are the whole interface to the AIE vector unit.
    @test occursin("vector.broadcast %", ir)
    @test occursin(r"vector\.load .*vector<16xf32>", ir)
    @test occursin(r"vector\.fma .*: vector<16xf32>", ir)
    @test occursin(r"vector\.store .*vector<16xf32>", ir)

    # The accumulator stays in a vector register across the k loop.
    @test occursin(r"scf\.for.*iter_args.*-> \(vector<16xf32>", ir)

    # They must be registered ops, not unregistered ones that happen to print:
    # the generic form is the tell, and it reaches aiecc as something no
    # pattern matches.
    @test !occursin("\"vector.fma\"", ir)

    # bf16 in, f32 accumulator: both fma operands must come from an extf on
    # bf16 or aiecc refuses to legalize the vector.fma.
    A = Tile{BFloat16, Tuple{16, 16}}
    C = Tile{Float32, Tuple{16, 16}}
    bf = lower(matmul_vec!, Tuple{A, A, C})
    @test occursin(r"vector\.load .*memref<16x16xbf16>, vector<16xbf16>", bf)
    @test count("arith.extf", bf) == 2
    @test occursin("arith.extf %16 : vector<16xbf16> to vector<16xf32>", bf) ||
        occursin(r"arith\.extf .*: vector<16xbf16> to vector<16xf32>", bf)
    @test occursin(r"vector\.fma .*: vector<16xf32>", bf)
    @test occursin(r"vector\.store .*vector<16xf32>", bf)

    # vector.fma is floating-point only, so integers spell the MAC out.
    I = Tile{Int32, Tuple{16, 16}}
    int_ir = lower(matmul_vec!, Tuple{I, I, I})
    @test !occursin("vector.fma", int_ir)
    @test occursin(r"arith\.muli .*: vector<16xi32>", int_ir)
    @test occursin(r"arith\.addi .*: vector<16xi32>", int_ir)

    # i16 -> i32 widens as vectors, not the scalar before the broadcast.
    I16 = Tile{Int16, Tuple{16, 16}}
    I32 = Tile{Int32, Tuple{16, 16}}
    mixed = lower(matmul_vec!, Tuple{I16, I16, I32})
    @test occursin(r"vector\.broadcast .*: i16 to vector<16xi16>", mixed)
    @test count("arith.extsi", mixed) == 2
    @test occursin(r"arith\.extsi .*: vector<16xi16> to vector<16xi32>", mixed)
    @test !occursin(r"arith\.extsi %\w+ : i16 to i32", mixed)

    # Narrowing an integer vector wraps, as one truncation.
    narrowed = lower(Tuple{I32, I16}) do a, c
        vstore!(vconvert(Vec{16, Int16}, vload(Vec{16, Int32}, a, 1, 1)), c, 1, 1)
    end
    @test occursin(r"arith\.trunci .*: vector<16xi32> to vector<16xi16>", narrowed)

    # An FP8 vector is decoded 32 lanes at a time and not otherwise.
    F = Tile{Float8_E4M3FN, Tuple{16, 16}}
    @test_throws "its only conversion is" lower(matmul_vec!, Tuple{F, F, C})
end

@testset "vector kernels compute the right answer" begin
    # Run it, rather than trust that vector.fma means what it reads like.
    S = Tile{Float32, Tuple{16, 16}}
    x = Float32[10i + j for i in 1:16, j in 1:16]
    y = Float32[i - 2j for i in 1:16, j in 1:16]
    z = zeros(Float32, 16, 16)
    run_kernel(matmul_vec!, Tuple{S, S, S}, x, y, z)
    @test z == x * y

    I = Tile{Int32, Tuple{16, 16}}
    p = Int32[10i + j for i in 1:16, j in 1:16]
    q = Int32[i - 2j for i in 1:16, j in 1:16]
    r = zeros(Int32, 16, 16)
    run_kernel(matmul_vec!, Tuple{I, I, I}, p, q, r)
    @test r == p * q

    # The bf16 -> f32 kernel: values are small integers, exact in bf16.
    A = Tile{BFloat16, Tuple{16, 16}}
    C = Tile{Float32, Tuple{16, 16}}
    u = BFloat16[(i + j) % 7 for i in 1:16, j in 1:16]
    v = BFloat16[(i - 2j) % 5 for i in 1:16, j in 1:16]
    w = zeros(Float32, 16, 16)
    run_kernel(matmul_vec!, Tuple{A, A, C}, u, v, w)
    @test w == Float32.(u) * Float32.(v)

    # The FP8 vector kernel is checked as MLIR above but cannot be run here:
    # lowering `vector<16xf8E4M3FN>` to LLVM asks x86's DataLayout for the
    # alignment of an FP8 vector, which it has no answer for, and MLIR 18
    # crashes rather than reporting it. The scalar FP8 kernels below do run.
end
